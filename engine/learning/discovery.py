"""New rules from Claude and changes from losses, a step of Training. The unchanged sweep and exam judge what comes out.

One register says which ideas were ever looked at, since when and in which month; it is written before anything is tested, and budget, trials and doubles read nothing else. A stopped round takes its
ideas out of it again. Whatever can not be read or written: no discovery in this round, said by name, and the round goes on."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq

from engine.core import runlock
from engine.core.state import atomic_write
from engine.decisions.approved import ALL, IDEAS, PROVEN, made_by
from engine.learning import compass_round, inventor
from engine.learning.engine_model import EMBARGO_MS, START
from engine.learning.lessons import MARKETS
from engine.learning.manifest import digest, sha256
from engine.strategies import catalog as rules

HOME, LAST = Path("logs/training/engine/ideas.json"), Path("state/ideas-last.json")      # the register, and apart from it the hash of its last record
FOUND = "ideas.json"      # what a round decided, in its own folder
BUDGET = 20


def identity(row):
    """What an idea is, however it is written: its parsed rules with the numbers in order of use, their values, scope, exits and stop."""
    names = {}

    def parsed(text):
        if text is None or not isinstance(text, str):
            return text
        tree = ast.parse(text.strip(), mode="eval").body
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in row["params"]:
                node.id = names.setdefault(node.id, f"p{len(names)}")
        return ast.dump(tree)
    said = [parsed(row[name]) for name in ("long", "short", "stop")] + [sorted((name, parsed(value) if name != "id" else None) for name, value in end.items()) for end in row["exits"]]
    values = {names.get(name, name): [one["start"], sorted(one["values"])] for name, one in row["params"].items()}
    return digest([row["path"], row["bar"], said, values, row["coins"], row["markets"]])


# ---------- the register ----------
class Off(ValueError):
    """No discovery in this round, and why."""


def register(root):
    """Every round's reservation in order: {round, month, inputs, ideas: [{idea, name, first_look_ms, row of an AI idea}], refused, ai, before, sha}, and before the AI is asked {round, month, asked_ms, ideas: []}. Raises Off when it is not whole. The last hash may be one
    record behind: then a stop came between the two files, before anything was evaluated."""
    try:
        rows, last = (json.loads((Path(root) / name).read_bytes()) if (Path(root) / name).exists() else empty for name, empty in ((HOME, []), (LAST, None)))
        before = None
        for row in rows:
            if type(rows) is not list or row["before"] != before or row["sha"] != digest({name: value for name, value in row.items() if name != "sha"}):
                raise ValueError("a record was changed")
            [(one["idea"], one["name"], one["first_look_ms"]) for one in row["ideas"]]
            before = row["sha"]
        if type(rows) is not list or last != before and (not rows or last != rows[-1]["before"]):
            raise ValueError("its last record is not the one that was written last")
        return rows
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise Off(f"the register of ideas is not whole: {type(error).__name__}: {error}"[:200]) from None


def record(root, check, make):
    """The register with what make(its records) adds to it, None for nothing. Under the lock, and both files are written; a record never changes."""
    path = Path(root) / HOME
    fd = runlock.open_lock(path.with_name("ideas.lock"))
    try:
        while not runlock.acquire_fd(fd):
            check()
            time.sleep(0.2)
        rows = register(root)
        if (body := make(rows)) is not None:
            body["before"] = rows[-1]["sha"] if rows else None
            rows.append({**body, "sha": digest(body)})
            atomic_write(path, json.dumps(rows, indent=1))
        if rows:
            atomic_write(Path(root) / LAST, json.dumps(rows[-1]["sha"]))
        return rows
    finally:
        runlock.release_fd(fd)
        os.close(fd)


def reserve(root, ident, month, inputs, looks, check, ai=None):
    """The records up to this round's own. looks: [(cutoff, idea, row)] in order. Written down before anything is evaluated."""
    def make(rows):
        if any(row["round"] == ident and "inputs" in row for row in rows):
            return None
        known, now = {one["idea"] for row in rows for one in row["ideas"]}, int(time.time() * 1000)
        left, ideas, refused = BUDGET - sum(len(row["ideas"]) for row in rows if row["month"] == month), {}, {}
        for cutoff, idea, row in looks:
            if idea in known or idea in ideas:
                continue
            if len(ideas) < left:
                ideas[idea] = {"idea": idea, "name": row["id"], "first_look_ms": cutoff, **({"row": {**row, "ai_ms": now, "name": f"invented by AI on {time.strftime('%d %b %Y', time.gmtime(now / 1000))}, before that found with hindsight possible"}} if "ai_ms" in row else {})}
            else:
                refused[idea] = row["id"]
        return {"round": ident, "month": month, "inputs": inputs, "ideas": list(ideas.values()), "refused": refused, "ai": ai}
    rows = record(root, check, make)
    mine = next(n for n, row in enumerate(rows) if row["round"] == ident and "inputs" in row)
    if rows[mine]["inputs"] != inputs:
        raise Off("this round reserved its ideas with other inputs")
    return rows[:mine + 1]


# ---------- the last round ----------
def last_round(root, ident, before_ms):
    """The folder of the round that was completed last before this one, or None. A record that can not be read is passed over."""
    done = []
    for path in (Path(root) / compass_round.HOME).glob("*/completed.json"):
        try:
            record = json.loads(path.read_bytes())
            if path.parent.name != ident and "engine" in record and record["completed_ms"] < before_ms:
                done.append((record["completed_ms"], path.parent))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return max(done)[1] if done else None


def unproven(folder):
    """The kinds of market without a PROVEN line on the list that this round made at its own border: names only. The lists of later months know the exam's year and are not opened."""
    try:
        lines = json.loads((folder / "sweep" / "approved.json").read_bytes())["lines"]
        proven = {line["scope"]["market"] for line in lines if line["level"] == PROVEN}
        return [] if ALL in proven else [name for name in MARKETS if name not in proven]
    except (OSError, ValueError, KeyError, TypeError):      # no such file: nothing is said
        return []


def became(folder):
    """{rule or idea: one word of inventor.FELL}: how far the best line of each came at the border of this round. No file of an exam is opened."""
    from engine.backtest.qualify import WHY

    lost, reached = "lost after costs", {WHY["none"]: "too few trades", WHY["earns"]: "lost after costs", WHY["enough"]: "too few trades", WHY["luck"]: "only luck"}      # in the order of the points themselves
    reached |= {**{WHY[name]: lost for name in ("folds", "month", "costs", "peak", "setting")}, **{WHY[name]: "unknown data" for name in ("minute", "live", "revised")}, WHY["coin"]: lost, WHY["replay"]: lost, WHY["no replay"]: "unknown data", PROVEN: "passed"}
    steps, out = list(reached), {}
    try:
        table = pq.read_table(folder / "sweep" / "qualification.parquet", columns=["strategy", "result"])
        for name, why in set(zip(table["strategy"].to_pylist(), table["result"].to_pylist())):
            step = next((n for n, text in enumerate(steps) if why.startswith(text)), -1)      # -1: another setting of it was chosen
            out[name] = max(out.get(name, -1), step)
        return {name: reached[steps[step]] for name, step in out.items() if step >= 0}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):      # then the AI hears "unknown data"
        return {}


# ---------- the step ----------
def line_of(row):
    """Its start values and first exit, in every market."""
    return {"strategy": row["id"], "settings_id": digest([row["long"], row["short"]])[:16], "params": rules.settings(row)[0], "exit": row["exits"][0]["id"], "scope": {"market": "all markets", "coins": "all coins"}, "spec": row}


def none(why):
    return {"off": why[:300], "record": None, "rows": [], "trials": [], "refused": {}, "ai": None}


def step(root, ident, taken, catalog, cutoffs, changes, off, last, month, pins, check, claude=False):
    """{off, record, rows, trials, refused, ai}: the rows for the sweep beside the catalogue; every idea ever looked at, since when, and the row it has in the sweep or None (qualify counts it from then
    on). taken(lines, start, end): engine.trades with one position a coin. changes: the proposals from losses of trade_log, each with its span, and an idea like any other. off: the rules the owner
    switched off: not offered to the AI, no parent of anything, and an idea equal to one only counts. last(): the folder of last_round, asked for only when the AI is. catalog: {id: row}. month: of the
    round's cutoff month, as YYYY-MM. pins: hashes of the round's inputs and code. claude: whether the operator opted in before the round.
    "off" in the answer: why there is no discovery; then nothing may be promoted, because the count of trials is not known."""
    try:
        first, ai, blocks = min(cutoffs), None, {name: row for name, row in catalog.items() if row["path"] == "blocks"}
        offered, still = {name: row for name, row in catalog.items() if name not in off}, {identity(row) for name, row in blocks.items() if name in off}
        doubles = {identity(row): name for name, row in blocks.items() if name not in off}
        changes = [(identity(row), row) for row in changes if row["nearest"] not in off]
        before = register(root)
        known = {one["idea"]: one for row in before for one in row["ideas"]}
        looks = [(row["from_ms"], idea, row) for idea, row in changes if idea not in doubles]
        if not claude:
            ai = {"why": "Claude is switched off by the owner", "answer": None, "refused": {}}
        elif any(row["round"] == ident for row in before):
            ai = {"why": "the question of this round was interrupted: it is not asked again", "answer": None, "refused": {}}      # when the round has its answer, its record counts and this does not
        elif (left := BUDGET - sum(len(row["ideas"]) for row in before if row["month"] == month) - len({idea for at, idea, _ in looks if at <= first} - set(known))) > 0:
            record(root, check, lambda rows: {"round": ident, "month": month, "asked_ms": int(time.time() * 1000), "ideas": []})      # one try a round, written down before it is made
            fell, markets = (became(folder), unproven(folder)) if (folder := last()) else ({}, [])
            tried = [{"long": one["row"]["long"], "short": one["row"]["short"], "became": fell.get(one["name"], "unknown data")} for one in known.values() if "row" in one]
            lines, end = [line_of(row) for name, row in blocks.items() if name in offered], first - EMBARGO_MS
            invented, ai = inventor.invent(offered, tried, lambda: inventor.weak_spots(lines, taken(lines, START, end), end), left, first, check, identity, fell, markets)
            ai["markets"] = markets if ai.get("model") else []      # only what was really answered was told
            looks += [(first, identity(row), row) for row in invented if identity(row) not in doubles]
            there = {**{idea: one["name"] for idea, one in known.items()}, **doubles}      # a failed idea too: it does not come in again under another name
            ai["refused"].update({row["id"]: f"the same as {there[identity(row)]}" for row in invented if identity(row) in there})
        looks.sort(key=lambda look: look[0])      # at one cutoff: losses, then the AI
        records = reserve(root, ident, month, digest([pins, month, cutoffs, list(catalog.items()), changes, sorted(off)]), looks, check, ai)
        trials = {one["idea"]: one for row in records for one in row["ideas"]}      # whoever was first keeps the idea: the same rule from the other side is no second row
        out = {*doubles, *still}
        rows = [(idea, {**row, "id": trials[idea]["name"]}) for idea, row in changes if idea in trials and "row" not in trials[idea] and idea not in out]
        rows += [(idea, one["row"]) for idea, one in trials.items() if "row" in one and idea not in out]      # an AI idea stays in the sweep: only the months after it was written down are clean proof
        inside, ai = {idea: row["id"] for idea, row in rows}, records[-1]["ai"]
        refused = {name: f"more than {BUDGET} new ideas in {month}" for name in records[-1]["refused"].values()}
        refused |= {row["id"]: f"the same as {doubles.get(idea) or trials[idea]['name']}" for _, idea, row in [*looks, *((0, *change) for change in changes)] if idea in doubles or idea in trials and trials[idea]["name"] != row["id"]}
        return {"off": None, "record": records[-1]["sha"], "rows": [row for _, row in rows], "refused": refused,
                "trials": [{**one, "ai_ms": one.get("row", {}).get("ai_ms"), "row": inside.get(idea)} for idea, one in trials.items()],
                "ai": ai and {"why": ai["why"], "refused": ai["refused"], "markets": ai.get("markets", []), "answer_sha256": ai["answer"] and digest(ai["answer"])}}      # its words stay in the register
    except (OSError, ValueError) as error:      # Pause and Stop are neither
        return none(f"{type(error).__name__}: {error}")


# ---------- the round's one decision ----------
def decide(folder, found):
    """Written once, before the sweep, active or off with its reason. Returns its hash, for the checkpoint and the lock."""
    try:
        atomic_write(Path(folder) / FOUND, json.dumps(found, allow_nan=False).encode())
    except OSError as error:
        raise compass_round.IdeasLost(f"the ideas of this round could not be written: {type(error).__name__}: {error}"[:300]) from None
    return sha256(Path(folder) / FOUND)


def decided(folder, sha):
    """That decision, and nothing else: a round never mends it and never changes it on the way."""
    try:
        body = (Path(folder) / FOUND).read_bytes()
        if hashlib.sha256(body).hexdigest() == sha:
            return json.loads(body)
    except OSError:
        pass
    raise compass_round.IdeasLost("the ideas of this round are gone, or not those it decided on before its sweep")


def tested(folder, found):
    """What the sweep and the lists of a round test beside the catalogue: the changes from losses, and since version 7 the ideas and the count of every one that was ever looked at. found: None in a
    round of before it."""
    return {"extra": compass_round.read(Path(folder) / "changes.json")["changes"]} if found is None or found["off"] else {"extra": found["rows"], "tried": found["trials"]}


def told(found, lists):
    """What the report says of discovery in plain lines (criteria 7). lists: [(from when, lines)] of the border and of every month after it."""
    if found is None:
        return []
    if found["off"]:
        return [f"Discovery was off in this round: {found['off']}. The number of tries is not known, so nobody is promoted."]
    out = [f"Discovery: {len(found['trials'])} ideas were ever looked at and all count in the luck check, refused ones too." + (f" The AI gave no ideas: {found['ai']['why']}." if found["ai"] and found["ai"]["why"] else "")]
    if found["ai"] and found["ai"]["markets"]:
        out.append(f"Claude was told that these kinds of market had no proven line on the list of the round before: {', '.join(found['ai']['markets'])}.")
    there = {}
    for at, line in ((at, line) for at, lines in lists for line in lines if made_by(line["spec"], IDEAS)):
        there.setdefault(f"{line['strategy']} ({line['spec']['name']})", {})[time.strftime("%b %Y", time.gmtime(at / 1000))] = True
    mine = [f"{name} from {', '.join(months)}" for name, months in there.items()]
    return [*out, f"Ideas on the lists, only as proven lines: {'; '.join(mine) or 'none'}. Only whole months after the day an idea was written down are clean proof of it.",
            "Criteria versions 3 to 5, 7 and 9 hold here; version 6 (the Demo replay and the unchanged 450 as rival) is not in it."]
