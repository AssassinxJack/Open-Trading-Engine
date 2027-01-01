"""Load and validate the strategy catalogue whose rules are evaluated in engine/backtest/blocks.rs."""
from __future__ import annotations

import ast
import itertools
import json
import operator
import re
from pathlib import Path

from engine.learning.manifest import digest

PATH = Path(__file__).with_name("catalog.json")
FAMILIES = ("trend", "breakout", "mean reversion", "momentum", "volatility", "volume and liquidity", "funding and basis",
            "positions and forced closing", "cross-asset", "market regime", "calendar and events")
BARS = {"1h": 1, "4h": 4, "6h": 6, "1d": 24}      # hours
OWN_EXITS = [{"id": "atr_1u"}, {"id": "atr_15m"}]
LONGEST, MOST_SETTINGS, WIDEST = 336, 24, 0.06
CANDLES, OI, RATIO, FORCED = "candles", "open interest", "account ratio", "forced closing"
VALUES = {**dict.fromkeys(("O", "H", "L", "C", "V", "Q", "DATR", "HOUR", "WDAY", "NYHOUR", "NYWDAY", "LEFT"), CANDLES), "AGE": "listing day",
          "PREM": "premium", "OI": OI, "CROWD": RATIO, "TOP": RATIO, "LIQL": FORCED, "LIQS": FORCED}
MATHS = {"abs": (1, 1), "ln": (1, 1), "sqrt": (1, 1), "min": (2, 99), "max": (2, 99)}
# x: any expression, n: a whole number, coin and size: a text
BLOCKS = {**dict.fromkeys(("ago", "highest", "lowest", "mean", "sd", "ema", "rsi", "chg", "slope", "z", "pctl", "count"), "xn"), "atr": "n", "flow": "n",
          "fund": "n", "on": "xx", "at_high": "xxn", "at_low": "xxn", "resid": "nn", "of": "cx", "bar": "bx", "rank": "x", "breadth": "x", "F": "f"}
FEED = {"flow": "taker volume", "fund": "funding", "rank": "monthly list", "breadth": "monthly list", "of": "BTC and ETH candles", "resid": "BTC and ETH candles"}
# Columns of the features table a rule may read, and the feed each comes from (BLOCKS.md section 8).
COLUMNS = {
    **dict.fromkeys(("vix",), "vix"), **dict.fromkeys(("us10y", "us2y"), "rates"), **dict.fromkeys(("spx", "ndx"), "shares"), "dxy": "dollar", "gold": "gold",
    "silver": "silver", "oil": "oil", "fng": "sentiment", "stable_usd": "stablecoins", "us_m2": "m2", "btc_dom_pct": "market cap", "total_mcap_usd": "market cap",
    "etf_btc_cum_musd": "etf", "etf_eth_cum_musd": "etf", "gbtc_usd": "grayscale", "ethe_usd": "grayscale", "btc_dvol": "options", "cb_premium_pct": "coinbase",
    "whale_btc_net_cum_usd": "whale", **dict.fromkeys(("btc_exch_net_cum_usd", "btc_active_addr", "btc_hash_rate", "btc_mvrv"), "network"),
    **dict.fromkeys(("hours_to_fomc", "hours_since_fomc", "hours_since_cpi", "hours_since_jobs", "cpi_surprise", "jobs_surprise", "days_to_us_holiday"), "calendar")}
KEYS = {"id", "name", "family", "source", "why", "path", "bar", "long", "short", "needs", "params", "side", "stop", "exits", "coins", "markets", "legacy", "nearest", "difference"}
EXIT_KEYS = {"id", "target", "trail", "leave_long", "leave_short", "hold"}
SIGNS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.And, ast.Or, ast.Not, ast.USub)


class Bad(ValueError):
    """The catalogue is not usable: which row, and why."""


def parse(text, bar, params, *, exit_side=False):
    """(the expression, the feeds it reads, its whole-number arguments). Anything BLOCKS.md does not know is refused."""
    feeds, whole = set(), []

    def go(node, inside=(), hours=BARS[bar]):
        if isinstance(node, (ast.BinOp, ast.UnaryOp)) and isinstance(node.op, SIGNS):
            for part in ast.iter_child_nodes(node):
                if isinstance(part, ast.expr):
                    go(part, inside, hours)
        elif isinstance(node, ast.BoolOp):
            [go(part, inside, hours) for part in node.values]
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], SIGNS):
            go(node.left, inside, hours), go(node.comparators[0], inside, hours)
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            pass
        elif isinstance(node, ast.Name) and node.id in VALUES:
            if node.id in ("LIQL", "LIQS") and hours != 24:
                raise Bad(f"{node.id} exists on day bars only")
            feeds.add(VALUES[node.id])
        elif isinstance(node, ast.Name) and (node.id in params or node.id == "SIDE" and exit_side):
            pass
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            call(node.func.id, node.args, inside, hours)
        else:
            raise Bad(f"not in the block language: {ast.unparse(node)}")

    def call(name, args, inside, hours):
        if name in MATHS:
            least, most = MATHS[name]
            if not least <= len(args) <= most:
                raise Bad(f"{name} with {len(args)} arguments")
            return [go(part, inside, hours) for part in args]
        kinds = BLOCKS.get(name)
        if kinds is None or len(args) != len(kinds) and (name, len(args)) != ("resid", 1):
            raise Bad(f"no such block: {name} with {len(args)} arguments")
        if name in ("rank", "breadth") and set(inside) & {"rank", "breadth", "of", "bar"} or name in ("of", "bar") and name in inside:
            raise Bad(f"{name} may not stand inside {inside[-1]}")
        feeds.add(FEED.get(name, CANDLES))
        for kind, part in zip(kinds, args):
            text = part.value if isinstance(part, ast.Constant) else None
            if kind == "n":
                names = {n.id for n in ast.walk(part) if isinstance(n, ast.Name)}
                if not names <= set(params) or any(isinstance(n, ast.Call) for n in ast.walk(part)):
                    raise Bad(f"{ast.unparse(part)} is not a number of bars")
                whole.append((ast.unparse(part), 0 if name in ("ago", "fund") else 2 if name == "slope" else 1))
            elif kind == "x":
                go(part, (*inside, name), hours)
            elif kind == "c" and text not in ("BTC", "ETH") or kind == "f" and text not in COLUMNS:
                raise Bad(f"{name}({text!r}) does not exist")
            elif kind == "f":
                feeds.add(COLUMNS[text])
            elif kind == "b":
                hours = BARS.get(text, 0)
                if hours <= BARS[bar] or hours % BARS[bar]:
                    raise Bad(f"bar({text!r}) is not a larger bar")

    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as error:
        raise Bad(f"cannot be read: {text}") from error
    go(tree)
    return tree, feeds, whole


def number(node, params):
    """What a window with its settings comes to: numbers, names and + - * / alone, worked out here and never run."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return params[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -number(node.operand, params)
    signs = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    if isinstance(node, ast.BinOp) and type(node.op) in signs:
        return signs[type(node.op)](number(node.left, params), number(node.right, params))
    raise Bad(f"not a number of bars: {ast.unparse(node)}")


def settings(row):
    """Every setting of a row, the start values first."""
    names = list(row["params"])
    start = {name: row["params"][name]["start"] for name in names}
    every = [dict(zip(names, values)) for values in itertools.product(*(row["params"][name]["values"] for name in names))]
    return [start, *(one for one in every if one != start)]


def settings_id(row, params, exit_id):
    return digest({"id": row["id"], "params": params, "exit": exit_id})[:16]


def check(row):
    if set(row) != KEYS:
        raise Bad(f"fields {sorted(set(row) ^ KEYS)}")
    if row["family"] not in FAMILIES or row["bar"] not in BARS and row["path"] == "blocks" or not re.fullmatch(r"[a-z][a-z0-9_]*", row["id"]):
        raise Bad("its id, family or bar")
    if not all(row[key] for key in ("name", "source", "why", "nearest", "difference")):
        raise Bad("source, reason, nearest strategy or difference is missing")
    if any(one["start"] not in one["values"] or len(set(one["values"])) != len(one["values"]) for one in row["params"].values()):
        raise Bad("the start value is not one of the values, or a value stands twice")
    if len(settings(row)) > MOST_SETTINGS or len({one["id"] for one in row["exits"]}) != len(row["exits"]) or len(row["exits"]) < 2:
        raise Bad("too many settings or fewer than two exits")
    if row["path"] == "own":
        if row["exits"] != OWN_EXITS:
            raise Bad("a strategy with its own code has the two exits of the desk")
        return
    if len(settings(row)) < 3:
        raise Bad("fewer than three settings")
    if row["path"] != "blocks" or row["side"] != "both" * bool(row["long"] and row["short"]) + "long" * (not row["short"]) + "short" * (not row["long"]):
        raise Bad("its path or side")
    feeds, whole = {CANDLES}, []
    texts = [(row["long"], False), (row["short"], False), (row["stop"], True)]
    for one in row["exits"]:
        if set(one) != EXIT_KEYS or not 12 <= one["hold"] <= LONGEST:
            raise Bad(f"exit {one.get('id')}")
        texts += [(one["target"], True), (one["trail"], True), (one["leave_long"], False), (one["leave_short"], False)]
    used = set()
    for text, exit_side in texts:
        if text is not None:
            tree, found, numbers = parse(text, row["bar"], row["params"], exit_side=exit_side)
            feeds |= found
            whole += numbers
            used |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if set(row["params"]) - used:
        raise Bad(f"settings without use: {sorted(set(row['params']) - used)}")
    for text, least in whole:
        for one in settings(row):
            n = number(ast.parse(text, mode="eval").body, one)
            if n != int(n) or n < least:
                raise Bad(f"{text} is not a number of bars with {one}")
    limit = re.fullmatch(r"min\(.+, (0\.\d+)\*C\)", row["stop"])
    if not limit or float(limit[1]) > WIDEST:
        raise Bad("the stop has no limit of at most 6%")
    if sorted(feeds) != row["needs"]:
        raise Bad(f"needs says {row['needs']}, the rule reads {sorted(feeds)}")


def load(path=PATH):
    """The rows of the catalogue, or Bad."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["strategies"]
    if len({row["id"] for row in rows}) != len(rows):
        raise Bad("an id stands twice")
    for row in rows:
        try:
            check(row)
        except (Bad, KeyError, TypeError) as error:
            raise Bad(f"{row.get('id')}: {type(error).__name__}: {error}") from error
    return rows
