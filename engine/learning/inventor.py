"""The AI that invents rules for discovery: one question a round to Claude, through the operator's Claude subscription, without tools, files or memory. Its answer is data: every idea goes through the
catalogue's own reader and a stricter one here, nothing of it is ever run, and without a usable answer there are no AI ideas and the round goes on. It never judges."""
from __future__ import annotations

import ast
from collections import Counter
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from engine.learning.engine_model import EMBARGO_MS, START
from engine.learning.lessons import MARKETS
from engine.learning.loss_review import round_loss_cause
from engine.strategies import catalog as rules

MODEL, EFFORT, LIMIT_S, LONGEST_ANSWER, LONGEST_RULE, MOST_SETTINGS, LOOK_BACK = "claude-opus-5-6", "medium", 900, 200_000, 600, 9, 9_600      # LOOK_BACK: the hours of bars that Demo reads anyway
FELL = ("too few trades", "lost after costs", "only luck", "double", "unknown data", "passed")      # all the AI may hear of what became of an earlier idea
NODES = (ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Constant, ast.Load, *rules.SIGNS)
ENVIRONMENT = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMDATA", "TEMP", "TMP")      # no key, no token
LANGUAGE = """You invent entry rules for a crypto futures research program. The program tests them itself on its own data, strictly and after all costs; most fail, and that is fine. Answer only with
the JSON asked for. An idea is a NEW economic mechanism or a clearly different use of the data, not another number in a known rule. Zero ideas is a good answer when you have none.
A rule is one expression that is true or false at the close of each bar of its parent; it fires when it turns true. Everything unknown makes it unknown, and then it does not fire.
Signs: + - * / < <= > >= == and or not, brackets, numbers, and your own numbers by name. No other sign, function or name exists.
Per coin: O H L C prices; V volume in coins; Q volume in dollars; DATR average daily range in price; OI open interest in coins; CROWD ln of Binance's long/short account ratio; TOP the same of large
accounts; PREM premium of the future over the index in percent; LIQL LIQS dollars of longs and of shorts closed by force on the day before, on 1d bars only; HOUR 0-23 and WDAY 0-6 (Monday 0) in UTC;
NYHOUR NYWDAY in New York; AGE days since listing.
Blocks, x an expression and n a whole number of bars: ago(x,n) x of n bars ago; highest(x,n) lowest(x,n) of the n bars BEFORE this one; mean(x,n) sd(x,n) ema(x,n) rsi(x,n) this bar included; chg(x,n)
x/ago(x,n)-1; slope(x,n) of a straight line; z(x,n) distance from the mean of the n bars before in deviations; pctl(x,n) share of the n bars before that were lower, 0 to 1; count(cond,n) how many of the n bars
before; atr(n) average range; flow(n) share of aggressive buying less selling, -1 to 1; fund(n) average funding over n days in percent per 8 hours, fund(0) the last one; on(a,b) 1 since a was last true and b was not;
at_high(x,y,n) at_low(x,y,n) x where y had its extreme; resid(n) the coin's n-bar change beside what Bitcoin explains; rank(x) place among the listed coins, 0 to 1; breadth(cond) share of the listed coins for which it is
true; of('BTC',x) of('ETH',x) x of that coin; bar('4h',x) bar('1d',x) x on that larger bar; abs ln sqrt min max; F('name') a market-wide number, daily unless said: """ + " ".join(rules.COLUMNS) + """.
Per idea: parent, the id of the known rule nearest to it, whose bar, stop and exits it takes over unchanged; reason, the economic reason in one or two sentences: who is forced to trade, or who is wrong, and why it lasts;
long and short, the two rules, or null for a side you leave out; numbers, one to three, each with a new name in small letters that neither the parent nor a block has, a start and two or three values around it, one of them the
start, at least 3 combinations and at most 9, the numbers in the parent's own stop and exits counted too. Use every number you name. Say nothing about dates or past events you remember: a rule must work from its inputs alone."""
NUMBER = {"type": "object", "properties": {"name": {"type": "string"}, "start": {"type": "number"}, "values": {"type": "array", "items": {"type": "number"}}}, "required": ["name", "start", "values"], "additionalProperties": False}
IDEA = {"type": "object", "properties": {"parent": {"type": "string"}, "reason": {"type": "string"}, "long": {"type": ["string", "null"]}, "short": {"type": ["string", "null"]}, "numbers": {"type": "array", "items": NUMBER}},
        "required": ["parent", "reason", "long", "short", "numbers"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {"ideas": {"type": "array", "items": IDEA}}, "required": ["ideas"], "additionalProperties": False}


def weak_spots(lines, table, end):
    """{rule: {market: [trades, average net bps], "losses": the commonest causes}}: where the known rules lost, and where they let a profit go (exit too late), before any month an idea is tested on: decided AND known before
    `end`."""
    number, net, market = table["line"].to_numpy(), table["net_bps"].to_numpy(zero_copy_only=False).astype(float), np.array(table["market"].to_pylist(), dtype=object)
    mfe, held = table["mfe_bps"].to_numpy(zero_copy_only=False), (table["exit_ms"].to_numpy(zero_copy_only=False) - table["entry_ms"].to_numpy(zero_copy_only=False)) / 60_000
    there = np.isfinite(net) & np.all([table[name].to_numpy(zero_copy_only=False) < end for name in ("decision_ms", "known_ms")], axis=0) & np.isin(market, MARKETS)
    out = {}
    for n, line in enumerate(lines):
        mine = np.flatnonzero((number == n) & there)
        causes = Counter(round_loss_cause({"net_bps": net[i], "mfe_bps": mfe[i], "hold_min": held[i]}) for i in mine[net[mine] < 0].tolist())
        out[line["strategy"]] = {**{str(name): [len(y), round(float(y.mean()), 1)] for name in sorted(set(market[mine])) for y in [net[mine][market[mine] == name]]}, "losses": dict(causes.most_common(2))}
    return out


def question(catalog, tried, weak, most, became, markets=()):
    known = [{name: row[name] for name in ("id", "family", "bar", "long", "short")} | {"numbers": {name: one["start"] for name, one in row["params"].items()}} | ({"became_in_the_last_round": became[row["id"]]} if row["id"] in became else {}) for row in catalog.values() if row["path"] == "blocks"]
    return json.dumps({"most_ideas": most, "known_rules": known, "tried_before_and_what_became_of_it": tried, "results_of_the_known_rules_after_costs_per_market_as_trades_and_average_bps": weak,
                       **({"kinds_of_market_without_a_proven_rule": list(markets)} if markets else {})}, separators=(",", ":"))


def ask(text, check, limit_s=LIMIT_S):
    """The whole answer of one call. Raises OSError or ValueError when there is none. Its working folder is empty, it has no tools, no settings, no memory and no other server."""
    if (program := shutil.which(os.environ.get("OKX_CLAUDE", "claude"))) is None:
        raise OSError("the Claude CLI is unavailable")
    command = [program, "-p", "--model", MODEL, "--effort", EFFORT, "--safe-mode", "--restricted", "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--no-chrome", "--no-session-persistence", "--permission-prompts", "none",
               "--system-prompt", LANGUAGE, "--json-schema", json.dumps(SCHEMA), "--output-format", "json"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as empty, tempfile.TemporaryFile() as asked, tempfile.TemporaryFile() as said:
        asked.write(text.encode())
        asked.seek(0)
        process, until = subprocess.Popen(command, cwd=empty, stdin=asked, stdout=said, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                          env={name: os.environ[name] for name in ENVIRONMENT if name in os.environ}), time.monotonic() + limit_s
        try:
            while process.poll() is None:
                check()
                if time.monotonic() > until:
                    raise OSError(f"no answer within {limit_s} seconds")
                time.sleep(.5)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise OSError(f"claude ended with {process.returncode}")
        said.seek(0)
        answer = said.read(LONGEST_ANSWER + 1)
    if len(answer) > LONGEST_ANSWER:
        raise ValueError("the answer is too long")
    return answer.decode()


def ideas_of(answer):
    """The list of ideas in an answer, still as it came. Raises ValueError when it is not one."""
    got = json.loads(answer)
    if not isinstance(got, dict) or got.get("is_error") is not False:
        raise ValueError(f"no answer: {str(got.get('result') if isinstance(got, dict) else got)[:150]}")      # no login, or the limit was reached
    if not isinstance(got.get("modelUsage"), dict) or set(got["modelUsage"]) != {MODEL}:
        raise ValueError("another model answered")
    if not isinstance(got.get("structured_output"), dict) or not isinstance(got["structured_output"].get("ideas"), list):
        raise ValueError("the answer is not a list of ideas")
    return got["structured_output"]["ideas"]


def row_of(idea, catalog, name, first_cutoff):
    """The catalogue row of one idea. Raises ValueError with the reason. Everything but the two rules, the numbers and the reason comes from its parent."""
    from engine.backtest import engine

    if not isinstance(idea, dict) or set(idea) != set(IDEA["properties"]) or not isinstance(idea["parent"], str) or not isinstance(idea["reason"], str) or not isinstance(idea["numbers"], list) or not 1 <= len(idea["numbers"]) <= 3:
        raise ValueError("not in the format")
    if (parent := catalog.get(idea["parent"])) is None or parent["path"] != "blocks":
        raise ValueError("its parent is no known rule")
    numbers, risk = {}, " ".join(str(text) for text in (parent["stop"], *(value for end in parent["exits"] for value in end.values())))
    for one in idea["numbers"]:
        if not isinstance(one, dict) or set(one) != set(NUMBER["properties"]) or not isinstance(one["name"], str) or not isinstance(one["values"], list) or not 2 <= len(one["values"]) <= 3:
            raise ValueError("a number is not in the format")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,19}", one["name"]) or one["name"] in {*parent["params"], *numbers, *rules.BLOCKS, *rules.MATHS, "and", "or", "not"}:
            raise ValueError("a number has a name that is taken or not allowed")
        if any(type(value) not in (int, float) or not abs(value) <= 1e6 for value in (one["start"], *one["values"])) or len(set(one["values"])) != len(one["values"]):
            raise ValueError("a number is not a number, or stands twice")
        numbers[one["name"]] = {"start": one["start"], "values": sorted(one["values"])}
    if math.prod(len(one["values"]) for one in numbers.values()) > MOST_SETTINGS:
        raise ValueError("too many combinations of numbers")
    texts = []
    for text in (idea["long"], idea["short"]):
        if text is not None:
            if not isinstance(text, str) or not text.strip() or len(text) > LONGEST_RULE or not re.fullmatch(r"""[A-Za-z0-9_ ().,+\-*/<>='"]+""", text):
                raise ValueError("a rule is empty, too long or has a sign that does not exist")
            text = text.strip().replace('"', "'")
            try:
                tree = ast.parse(text, mode="eval")
            except (SyntaxError, RecursionError, MemoryError):
                raise ValueError("a rule can not be read") from None
            if any(not isinstance(node, NODES) or isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) > 1e9 for node in ast.walk(tree)):      # before anything is worked out: no power, no other sign
                raise ValueError("a rule uses something that does not exist")
            windows = [arg for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) for kind, arg in zip(rules.BLOCKS.get(node.func.id, ""), node.args) if kind == "n"]
            if any(not (isinstance(arg, ast.Constant) and type(arg.value) is int or isinstance(arg, ast.Name) and arg.id in numbers) for arg in windows):
                raise ValueError("a number of bars is a whole number or one of its own numbers")
        texts.append(text)
    if texts == [None, None]:
        raise ValueError("it has no rule")
    params = {**{key: one for key, one in parent["params"].items() if re.search(rf"\b{key}\b", risk)}, **numbers}
    row = {**parent, "id": name, "name": "invented by AI", "source": ["engine/learning/inventor.py"], "why": " ".join(re.sub(r"[^\x20-\x7e]", " ", idea["reason"]).split())[:500] or "no reason", "long": texts[0], "short": texts[1],
           "side": "both" if None not in texts else "short" if texts[0] is None else "long", "params": params, "nearest": parent["id"], "difference": "another rule under the same stop and exits", "legacy": False}
    try:
        feeds = {rules.CANDLES}.union(*(rules.parse(text, row["bar"], params, exit_side=side)[1] for text, side in [(text, False) for text in texts] + [
            (row["stop"], True), *((end[key], key in ("target", "trail")) for end in row["exits"] for key in ("target", "trail", "leave_long", "leave_short"))] if text is not None))
        row["needs"] = sorted(feeds)
        if math.prod(len(one["values"]) for one in params.values()) > MOST_SETTINGS:
            raise ValueError("too many combinations with those of its parent's stop and exits")
        rules.check(row)
        if max(engine.hours_needed([{"spec": row, "params": one, "exit": row["exits"][0]["id"]}]) for one in rules.settings(row)) > LOOK_BACK:
            raise ValueError("it looks back further than Demo reads")
    except (KeyError, TypeError, ArithmeticError, RecursionError) as error:
        raise ValueError(f"it can not be read: {type(error).__name__}") from None
    return {**row, "found_on": [START, first_cutoff - EMBARGO_MS], "ai_ms": None}      # when: discovery.reserve, at the moment it is written down


def invent(catalog, tried, weak, most, first_cutoff, check, identity, became, markets=()):
    """([rows], {why, answer, refused, took_s, model}): the usable ideas in the order of the answer, and what the register keeps of it. Never raises but for Pause and Stop."""
    said, rows, asked = {"why": None, "answer": None, "refused": {}, "took_s": None, "model": None}, [], time.monotonic()
    try:
        text = question(catalog, tried, weak(), most, became, markets)
        asked = time.monotonic()
        said["answer"] = ask(text, check)
        ideas, said["model"] = ideas_of(said["answer"]), MODEL
        for n, idea in enumerate(ideas):
            try:
                row = row_of(idea, catalog, "ai", first_cutoff)
                rows.append({**row, "id": f"ai_{identity(row)[:12]}"})
            except (ValueError, ArithmeticError, RecursionError) as error:
                said["refused"][str(n)] = str(error)[:200]
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        rows, said["why"] = [], f"{type(error).__name__}: {error}"[:200]
    said["took_s"] = round(time.monotonic() - asked, 1)
    return rows, said
