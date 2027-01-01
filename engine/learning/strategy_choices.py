"""Save operator strategy choices alongside the strategy registry.

state/strategies.json holds only strategy overrides. A round freezes the outcome once, when it starts
(freeze), and keeps it in its own checkpoint and round.json. A change therefore counts from the next round. Demo reads
demo_off every minute: a strategy that is off opens nothing new, and open positions keep their exits. Nothing here
starts a round, trades, or touches exits, stops, size or risk.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time

from engine.core.log_io import append_jsonl, read_jsonl
from engine.core.state import atomic_write
from engine.learning.manifest import digest
from engine.learning.strategy_registry import DEFAULTS, REGISTRY, Strategy
from engine.strategies import new_rules

STORE = Path("state") / "strategies.json"
SPARE = STORE.with_name("strategies.good.json")   # the same choice once more
JOURNAL = STORE.with_name("strategies.journal.jsonl")   # what was saved and approved: the choices count only when it knows them
CLAUDE = "_claude"
HMM = "_hmm"
RECEIPT = "strategies.json"   # in a round's folder: what it froze when it started
LOST = "Nothing new starts with a guess: open Settings > Strategy Engine on the desk PC and press Start again."
KEYS = tuple(key for key, _ in DEFAULTS)
MOST_VALUES, MOST_TESTS = 4, 24   # per value list, per strategy; a round tests at most strategy_tuning.TRIALS in all
FIELDS = {"training", "demo", "archived", "title", "description", "parameters", "ranges", "package", "licence_ok", "made_ms",
          "script", "chosen_ms"}   # saved script text and the time it was selected
# {engine strategy: id of the saved script or researched strategy a builder made it from}. A round learns
# from it automatically. A standalone account requires explicit approval.
BUILT_FROM = {"vol_breakout": "research_01", "turtle_soup": "research_02", "supertrend_4h": "research_04", "vix_fix": "research_05",
              "nr7_breakout": "research_03", "kama_trend": "research_06", "streak_4h": "research_07", "residual_btc": "research_08",
              "tsmom_1d": "research_09", "camarilla_fade": "research_10", "rsi2_pullback": "research_11", "taker_divergence": "research_12",
              "vwap_reclaim": "research_13", "ichimoku_4h": "research_14", "funding_extreme": "research_15", "outside_bar_4h": "research_16",
              "session_breakout": "research_17", "pivot_fade_4h": "research_18", "weekend_long": "research_19", "rsi_divergence": "research_20",
              **{name: f"research_{number}" for number, name in enumerate(new_rules.TRADED, 21)}}

# Reasons these strategies are excluded from training.
NOT_TAUGHT = {"cmom": "the historical data omit weekly momentum inputs",
              "mtf_momentum": "required price ticks are unavailable"}


@dataclass(frozen=True)
class Chosen(Strategy):
    """An engine strategy with the owner's own entry filters to test. Baseline, exits and evidence rules stay the engine's."""
    tests: tuple = ()

    def options(self):
        for parameters in self.tests:
            yield {"strategy": self.name, "parameters": dict(parameters), "exit": self.reference}
        yield from (option for option in super().options() if option["exit"] != self.reference)


def entry_filter(got):
    """One complete entry filter, or a plain reason why not."""
    if not isinstance(got, dict) or got.keys() != set(KEYS):
        raise ValueError(f"An entry filter needs exactly {', '.join(KEYS)}.")
    for key, value in got.items():
        if key == "max_range_bps" and value is None:
            continue
        if type(value) not in (int, float) or not 0 <= value <= 1e12:
            raise ValueError(f"{key}: use a number from 0 to 1,000,000,000,000.")
    if got["max_range_bps"] is not None and got["max_range_bps"] <= got["min_range_bps"]:
        raise ValueError("max_range_bps must be above min_range_bps.")
    return got


def filters(parameters, ranges):
    """The filter itself, then the filter with one value changed at a time, as the engine's own ranges do."""
    entry_filter(parameters)
    if not isinstance(ranges, dict) or not ranges.keys() <= set(KEYS) or any(
            not isinstance(values, (list, tuple)) or len(values) > MOST_VALUES for values in ranges.values()):
        raise ValueError(f"Ranges: at most {MOST_VALUES} values each for {', '.join(KEYS)}.")
    return [entry_filter(got) for got in (parameters, *({**parameters, key: value} for key, values in ranges.items() for value in values))]


def _json(path):
    """One file's JSON, None without that file, ValueError when it cannot be read as JSON."""
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (ValueError, RecursionError):
        raise ValueError(f"{path.name} is damaged.") from None


def _read(path):
    """(digest, choices) of one file, or None without it. Any missing or changed part of it is an error."""
    got = _json(path)
    if got is None and not path.exists():
        return None
    saved = got.get("strategies") if isinstance(got, dict) and got.get("schema") == 1 else None
    if not isinstance(saved, dict) or got.get("digest") != digest(saved) or any(
            not isinstance(entry, dict) or not entry.keys() <= FIELDS
            or any(type(entry[flag]) is not bool for flag in ("training", "demo", "archived") if flag in entry)
            or any(not isinstance(entry[key], dict) for key in ("package", "script") if key in entry)
            for name, entry in saved.items()):
        raise ValueError(f"{path.name} is damaged.")
    return got["digest"], saved


def journal(root):
    """Every save and every approval, one line each, apart from the choices themselves."""
    path = Path(root) / JOURNAL
    if not path.exists():
        return []
    damaged = object()
    rows = list(read_jsonl(path, damaged=damaged))
    if rows and rows[-1] is damaged:
        rows.pop()   # a line cut off by a crash was never written; the next save trims it
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path.name} is damaged.")
    return rows


def _load(root):
    """(choices, approvals on record). Lost, damaged, cut short or changed by hand: an error, never "all on"."""
    try:
        return _load_once(Path(root))
    except (OSError, ValueError):   # a save between two reads looks like damage: look once more before saying so
        time.sleep(0.3)
        return _load_once(Path(root))


def _load_once(root):
    found = {}
    try:
        lines = journal(root)
        for path in (STORE, SPARE):
            try:
                if got := _read(root / path):
                    found.setdefault(*got)
            except ValueError:
                if not lines:
                    raise
    except ValueError as error:
        raise ValueError(f"{error} {LOST}") from None
    saves = [row.get("digest") for row in lines if row.get("event") == "save"]
    if not saves and not found:
        return {}, frozenset()   # nothing was ever chosen here
    known = next((known for known in saves[-1:] + saves[-2:-1] if known in found), None)   # the one before: a save that never finished
    if known is None:
        raise ValueError(f"The saved strategy choices are lost or were changed by hand. {LOST}")
    return found[known], frozenset((row["id"], row["digest"]) for row in lines if row.get("event") == "approve" and {"id", "digest"} <= row.keys())


def load(root):
    return _load(root)[0]


def save(root, saved, *, approve=None, who="", now_ms=None):
    """The journal line first, then the spare copy, then the file. approve: the entry the owner approved with this save."""
    root, at = Path(root), int(time.time() * 1000) if now_ms is None else now_ms
    seal = digest(saved)
    (root / JOURNAL).parent.mkdir(parents=True, exist_ok=True)
    with append_jsonl(root / JOURNAL, sync=True) as log:
        for row in ([{"event": "approve", "id": approve, "digest": effective(saved[approve]), "licence": saved[approve]["licence_ok"]}] if approve else []) + [
                {"event": "save", "digest": seal}]:
            log.write(json.dumps({**row, "at_ms": at, "who": who}, ensure_ascii=False) + "\n")
    data = json.dumps({"schema": 1, "digest": seal, "strategies": saved}, allow_nan=False, ensure_ascii=False, sort_keys=True)
    for path in (SPARE, STORE):
        atomic_write(root / path, data)


def settings_of(entry):
    """(entry filter, values to try) of a copy or import: the owner's edits, else what its package says."""
    package = entry.get("package") or {}
    return (entry.get("parameters", package.get("parameters")) or dict(DEFAULTS), entry.get("ranges", package.get("ranges")) or {})


def effective(entry):
    """What an approval covers: the package with the entry filters that are really used. A new name changes nothing."""
    parameters, ranges = settings_of(entry)
    return digest({"package": entry["package"], "parameters": parameters, "ranges": ranges})


def approvals(root, saved):
    """The own strategies the owner approved exactly as they are now, with a licence, on record in the journal."""
    record = _load(root)[1]
    return frozenset(name for name, entry in saved.items() if "package" in entry and entry.get("licence_ok") and (name, effective(entry)) in record)


def base_of(name, entry):
    """The engine strategy that makes this entry's signals, or None: the engine has no signal code for it."""
    base = name if name in REGISTRY else ((entry.get("package") or {}).get("rules") or {}).get("engine")
    return base if isinstance(base, str) and base in REGISTRY else None


def enabled(name, entry, approved=frozenset(), switch="training"):
    if entry.get("archived"):
        return False
    if name in BUILT_FROM and switch == "demo":
        return bool(entry.get("demo") and entry.get("licence_ok"))
    return entry.get("demo" if switch == "model" else switch, True) if name in REGISTRY else bool(entry.get(switch) and name in approved and base_of(name, entry))


def chosen(saved, approved=frozenset()):
    """{engine strategy: None (exactly as the engine has it) or the entry filters its next round tests}."""
    out = {}
    for name, spec in REGISTRY.items():
        own = saved.get(name, {})
        if not enabled(name, own):
            continue
        defaults = dict(spec.defaults)
        copies = [entry for key, entry in saved.items() if key not in REGISTRY and enabled(key, entry, approved) and base_of(key, entry) == name]
        if not copies and not own.keys() & {"parameters", "ranges"}:
            out[name] = None
            continue
        tests = filters(defaults, own.get("ranges", dict(spec.ranges)))
        for pair in ([(own["parameters"], {})] if "parameters" in own else []) + list(map(settings_of, copies)):
            tests += filters(*pair)
        out[name] = [got for i, got in enumerate(tests) if got != defaults and got not in tests[:i]]
        if len(out[name]) > MOST_TESTS:
            raise ValueError(f"{name}: at most {MOST_TESTS} entry filters to test, copies included. Now {len(out[name])}.")
    if not out:
        raise ValueError("At least one engine strategy must stay on for Training.")
    return out


def freeze(root):
    """What the round that starts now uses, and every resume of it: its receipt (RECEIPT)."""
    saved, owner = load(root), established(root)
    if not owner and any((_json(path) or {}).get("owner_choice") for path in (Path(root) / "logs" / "training" / "compass").glob(f"*/{RECEIPT}")):
        raise ValueError(f"The saved strategy choices are gone, while an earlier round used a choice of the owner. {LOST}")
    return {"owner_choice": owner, "strategies": chosen(saved, approvals(root, saved))}


def established(root):
    """Has the owner ever saved a choice here?"""
    return (Path(root) / JOURNAL).exists()


def demo_off(root, switch="demo"):
    """The engine strategies that may open nothing new in Demo. switch "model": in the account of a round's model, which
    trades every strategy it learned from; only what the owner really switched off stays out."""
    saved = load(root)
    return frozenset(name for name in REGISTRY if not enabled(name, saved.get(name, {}), switch=switch))


def claude_on(root) -> bool:
    return training_on(root, CLAUDE)


def training_default(option) -> bool:
    return option == HMM


def training_on(root, option) -> bool:
    """Claude needs an explicit saved opt-in. HMM keeps its local default."""
    root = Path(root)
    try:
        saved = load(root)
        if option in saved and saved[option].get("training") is not True:
            return False
        if established(root):
            last = next((row.get("digest") for row in reversed(journal(root)) if row.get("event") == "save"), None)
            return last == digest(saved) and (option in saved or training_default(option))
        return training_default(option) and not any((_json(path) or {}).get("owner_choice")
                                                    for path in (root / "logs/training/compass").glob(f"*/{RECEIPT}"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def registry(frozen):
    """The strategies of one round, from what it froze. Missing, empty or unknown stops the round: never "all of them"."""
    if not isinstance(frozen, dict) or not frozen or not frozen.keys() <= REGISTRY.keys():
        raise ValueError("The round's frozen strategy choice is missing or names an unknown strategy.")
    out = {}
    for name, spec in REGISTRY.items():
        if name not in frozen:
            continue
        tests = frozen[name]
        if tests is not None and not isinstance(tests, list):
            raise ValueError("The round's frozen strategy choice is damaged.")
        out[name] = spec if tests is None else Chosen(**{**vars(spec), "tests": tuple(map(entry_filter, tests))})
    return out
