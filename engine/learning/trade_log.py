"""Every closed trade of the engine model, and what the next round learns from it (B449, contract schema 8).

A row holds the exact line, the features at the decision, the costs, the result and, for a loss, its cause (loss_review's rule). The next
round reads the rows as training rows (engine_model.with_logged). When losses of one line keep the same cause, proposals() names one
change to that line: another exit, another setting, or staying out of one market. Never another stop. A change is only a candidate: it goes
into the sweep as one trial more and is used when it passes the criteria there, on trades it was not made from.
"""
from collections import Counter, defaultdict
import json
import logging
import math
from pathlib import Path
import re
import time

from engine.core.log_io import append_jsonl
from engine.core.state import atomic_write
from engine.learning.loss_review import round_loss_cause
from engine.learning.manifest import digest

HOME = Path("logs/training/engine/closed_trades.jsonl")
FIELDS = ("strategy", "settings_id", "exit", "level", "symbol", "side", "market", "busy30", "decision_ms", "entry_ms", "exit_ms", "features",
          "costs", "expected_cost_bps", "gross_bps", "net_bps", "mfe_bps", "mae_bps", "reason", "source", "model_version")
WORDS = ("strategy", "settings_id", "exit", "level", "symbol", "market", "reason", "source", "model_version")
NUMBERS = ("expected_cost_bps", "gross_bps", "net_bps", "mfe_bps", "mae_bps")
ROW_ID = re.compile(r"[0-9a-f]{64}")
REPEATED = 10   # this many losses of one line with the same cause, and at least half of its losses, before a change is proposed
_log = logging.getLogger(__name__)


def fire_key(row):
    """Canonical identity of an hourly Demo fire, across model versions."""
    return tuple(row[name] for name in ("symbol", "decision_ms", "side", "strategy", "settings_id", "exit", "market", "coins"))


def _id(row):
    if "coins" in row:
        return digest([row["source"], row["model_version"], *fire_key(row)])
    return digest([row[name] for name in ("source", "model_version", "strategy", "settings_id", "exit", "symbol", "decision_ms")])


def row_of(trade):
    """The one row of a closed trade. Raises when a field is missing: a trade without its inputs can teach nothing."""
    row = {name: trade[name] for name in (*FIELDS, *(name for name in ("costs_said", "exam", "coins", "received_ms") if name in trade))}
    if not row["decision_ms"] <= row["entry_ms"] <= row["exit_ms"] or not math.isfinite(row["net_bps"]):
        raise ValueError("a closed trade has no valid times or result")
    row["features"] = {name: None if value is None or not math.isfinite(value) else float(value) for name, value in row["features"].items()}
    row["cause"] = round_loss_cause({"net_bps": row["net_bps"], "mfe_bps": row["mfe_bps"], "fwd_1d_bps": trade.get("fwd_1d_bps"),
                                     "hold_min": (row["exit_ms"] - row["entry_ms"]) / 60_000})
    return {"id": _id(row), **row}


def read(root):
    """All rows once, in the order they were written. A last line cut off by a crash is not a row yet; a whole line that is no row (whole)
    is left out."""
    return _rows(Path(root) / HOME)[0]


def _rows(path):
    try:
        lines = path.read_bytes().split(b"\n")
    except FileNotFoundError:
        return [], []
    good, bad = {}, []
    for number, line in enumerate(lines[:-1], 1):
        if line:
            row = _whole(line)
            if row is None:
                bad.append(number)
            else:
                good[row["id"]] = row
    return list(good.values()), bad


def _whole(line):
    try:
        return whole(json.loads(line))
    except (ValueError, RecursionError):
        return None


def whole(row):
    """The row when every field a later step reads has the right kind and a possible value, else None."""
    from engine.decisions.approved import BUSIEST, EVERY_COIN
    from engine.learning.lessons import MARKETS

    if not isinstance(row, dict):
        return None
    word = lambda value: isinstance(value, str) and bool(value.strip())   # noqa: E731
    number = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < 1e30   # noqa: E731
    try:
        fine = (word(row["id"]) and ROW_ID.fullmatch(row["id"])
                and all(word(row[name]) for name in WORDS) and all(number(row[name]) for name in NUMBERS)
                and (word(row["cause"]) or row["cause"] is None and row["net_bps"] >= 0)
                and row["market"] in (*MARKETS, "situation unknown") and type(row["busy30"]) is bool and type(row["side"]) is int and row["side"] in (1, -1)
                and all(type(row[name]) is int for name in ("decision_ms", "entry_ms", "exit_ms"))
                and 1_388_534_400_000 <= row["decision_ms"] <= row["entry_ms"] <= row["exit_ms"] < 4_102_444_800_000   # 2014 to 2100
                and ("coins" not in row or row["coins"] == EVERY_COIN or row["coins"] == BUSIEST and row["busy30"])
                and ("received_ms" not in row or type(row["received_ms"]) is int and row["exit_ms"] <= row["received_ms"] < 4_102_444_800_000)
                and all(word(name) and (value is None or number(value)) for name, value in row["features"].items())
                and all(word(name) and number(value) for name, value in row["costs"].items())
                and ("costs_said" not in row or word(row["costs_said"]))
                and all(word(name) and (value is None or number(value)) for name, value in row.get("exam", {}).items()))
    except (KeyError, TypeError, AttributeError):
        return None
    return row if fine else None


def frozen(root, folder):
    """The log as it stood when the round first asked, kept in the round's folder: every step of the round reads this one, whatever Demo closes
    meanwhile. Returns (rows, the numbers of the lines that are no row)."""
    copy = Path(folder) / "closed-trades.jsonl"
    if not copy.is_file():
        try:
            data = (Path(root) / HOME).read_bytes()
        except FileNotFoundError:
            data = b""
        atomic_write(copy, data)
    return _rows(copy)


def log(root, trades):
    """Add whole closed trades and report skipped rows. Safe to repeat."""
    path = Path(root) / HOME
    new, skipped = {}, 0
    for trade in trades:
        try:
            prepared = "id" in trade or "cause" in trade
            row = trade if prepared else row_of(trade)
            if whole(row) is None:
                skipped += 1
                continue
            if prepared:
                row = {**row, "id": _id(row)}
            previous = new.get(row["id"])
            if previous is None or row.get("received_ms", math.inf) < previous.get("received_ms", math.inf):
                json.dumps(row, allow_nan=False)   # reject any non-JSON fields before entering the append transaction
                new[row["id"]] = row
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            skipped += 1
    if skipped:
        _log.warning("closed trades: skipped %d invalid row(s)", skipped)
    if not new:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with append_jsonl(path, sync=True) as out:
        known = {row["id"] for row in read(root)}
        lines, now = [], time.time_ns() // 1_000_000
        for key, row in new.items():
            if key not in known:
                if row["source"] == "demo" and "coins" in row and "received_ms" not in row and row["exit_ms"] <= now:
                    row = {**row, "received_ms": now}
                lines.append(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
        out.writelines(lines)
    return len(lines)


def _demo(rows):
    eligible = (row for row in rows if whole(row) is not None and row["source"] == "demo" and "received_ms" in row
                and "coins" in row and row["decision_ms"] % 3_600_000 == 0)
    first = {}
    for row in sorted(eligible, key=lambda row: row["received_ms"]):
        first.setdefault(fire_key(row), row)
    return list(first.values())


def usable(rows, border_ms, embargo_ms):
    """One Demo row per canonical fire, with its receipt before the exclusive cutoff."""
    return [row for row in _demo(rows) if row["received_ms"] < border_ms - embargo_ms]


def proposals(rows, catalog, borders, embargo_ms):
    """Rebuild loss proposals at each cutoff. The final cutoff also freezes them for the exam."""
    borders, rows = sorted(set(borders)), _demo(rows)
    if not borders:
        return [], []
    spans = []
    for border, until in zip(borders, [*borders[1:], None]):
        now = _proposals([row for row in rows if row["received_ms"] < border - embargo_ms], catalog)
        spans.extend({**row, "from_ms": border, "until_ms": until} for row in now)
    made = {row["id"] for row in now}
    return spans, [row for row in _proposals(rows, catalog) if row["id"] not in made]


def _proposals(rows, catalog):
    """catalog: {strategy id: its row}."""
    from engine.learning.lessons import MARKETS

    lines = defaultdict(list)
    for row in rows:
        lines[row["strategy"], row["settings_id"], row["exit"]].append(row)
    out = []
    for (strategy, settings_id, exit_id), mine in sorted(lines.items()):
        losses, spec = [row for row in mine if row["net_bps"] < 0], catalog.get(strategy)
        causes = Counter(row["cause"] for row in losses)
        cause, times = causes.most_common(1)[0] if causes else (None, 0)
        if spec is None or spec["path"] != "blocks" or times < REPEATED or 2 * times < len(losses):
            continue
        others = [one for one in spec["exits"] if one["id"] != exit_id]
        per_market = Counter()
        for row in mine:
            per_market[row["market"]] += row["net_bps"]
        worst = min(sorted(per_market), key=per_market.get)
        if cause in ("exit too late", "out too soon") and others:
            change, body = {"exit": others[0]["id"]}, {**spec, "exits": others}
        elif worst in MARKETS and per_market[worst] < 0:
            change, body = {"skip_market": worst}, {**spec, "markets": [name for name in MARKETS if name != worst]}
        elif (moved := _other_setting(spec, settings_id, exit_id)) is not None:
            change, body = {"setting": moved[0]}, {**spec, "params": moved[1]}
        else:
            continue
        out.append({**body, "id": f"{strategy}_changed_{digest([settings_id, change])[:8]}", "nearest": strategy, "stop": spec["stop"],
                    "change": change, "cause": cause, "losses": times, "from_settings_id": settings_id,
                    "found_on": [min(row["decision_ms"] for row in mine), max(row["exit_ms"] for row in mine)]})
    return out


def _other_setting(spec, settings_id, exit_id):
    """The first number of the losing setting itself that can go one step away: the change has only that new number, all others keep their
    grid. A number of the stop is never touched. None: the setting is not one of the catalogue."""
    from engine.strategies import catalog

    lost = next((params for params in catalog.settings(spec) if catalog.settings_id(spec, params, exit_id) == settings_id), None)
    if lost is None:
        return None
    for name, param in sorted(spec["params"].items()):
        if name in re.findall("[A-Za-z_][A-Za-z_0-9]*", spec["stop"]):
            continue
        values = param["values"]
        at = values.index(lost[name])
        if len(values) > 1:
            new = values[at + 1] if at + 1 < len(values) else values[at - 1]
            return {name: [lost[name], new]}, {**spec["params"], name: {"start": new, "values": [new]}}
    return None
