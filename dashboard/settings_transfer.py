"""Portable settings from the existing dashboard and next-round strategy stores."""
from contextlib import contextmanager
from pathlib import Path

from dashboard import gear_store as gear, strategy_manager as manager
from dashboard.gear_store import Refused
from engine.learning import strategy_choices as choices

FORMAT = "open-trading-engine-settings"
OPTIONS = {"hmm": choices.HMM, "discovery": choices.CLAUDE}
CLAUDE_NOTICE = "Claude ideas: Off to On. Training then sends your rules and results per market to Anthropic on your own subscription."
PORTABLE = {key: row for key, row in gear.ROWS.items()
            if "path" not in row and row["mark"] in ("safe", "saved")
            and row["type"] in ("bool", "choice", "int", "number")}


@contextmanager
def _read(root):
    # Match the strategy editor's lock order. Ordinary dashboard edits take only the gear lock.
    with manager._lock, gear._lock:
        try:
            yield choices.load(root), gear._overlay(root)
        except Refused:
            raise
        except (ValueError, RecursionError):
            raise Refused("The settings could not be read or validated.") from None


def export(root):
    with _read(root) as (strategies, dashboard):
        settings = {}
        for (card, key), row in PORTABLE.items():
            settings.setdefault(card, {})[key] = gear.value(root, card, key)
        layout = {}
        saved = gear.for_browser(root)["display"]
        for page, cards in gear.CARDS.items():
            order = f"{page}.order"
            layout[order] = saved.get(order, [])
            for card in cards.keys() - gear.ALWAYS_SHOWN:
                key = f"{page}.{card}"
                layout[key] = {"show": saved.get(key, {}).get("show", True)}
        safe = {}
        for sid in choices.REGISTRY:
            entry = strategies.get(sid, {})
            fields = {k: entry[k] for k in ("parameters", "ranges") if k in entry}
            _entry(sid, {"training": entry.get("training", True), **fields})
            safe[sid] = {"training": entry.get("training", True), **fields}
        return {"format": FORMAT, "version": 1, "dashboard": settings, "layout": layout,
                "training": {k: choices.training_on(root, v) for k, v in OPTIONS.items()},
                "strategies": safe}


def _entry(sid, value):
    if (sid not in choices.REGISTRY or not isinstance(value, dict) or type(value.get("training")) is not bool
            or value.keys() - {"training", "parameters", "ranges"}):
        raise Refused("Each entry must be a built-in strategy with a Training switch and optional entry filters.")
    spec = choices.REGISTRY[sid]
    defaults = {"training": True, "parameters": dict(spec.defaults),
                "ranges": {k: list(v) for k, v in spec.ranges}}
    current = {**defaults, **value}
    choices.filters(current["parameters"], current["ranges"])
    return defaults, current


def _plan(root, profile, strategies, dashboard):
    if (not isinstance(profile, dict) or profile.keys() != {"format", "version", "dashboard", "layout", "training", "strategies"}
            or profile["format"] != FORMAT or type(profile["version"]) is not int or profile["version"] != 1
            or not all(isinstance(profile[k], dict) for k in ("dashboard", "layout", "training", "strategies"))):
        raise Refused("Choose an Open Trading Engine settings file (format version 1).")
    new_gear = {card: dict(values) for card, values in dashboard.items()}
    new_strategies = dict(strategies)
    changes = []

    for card, values in profile["dashboard"].items():
        if not isinstance(values, dict) or not values:
            raise Refused("Invalid dashboard settings section.")
        for key, value in values.items():
            row = PORTABLE.get((card, key))
            if row is None:
                raise Refused("The file contains a nonportable dashboard setting.")
            gear.check(row, value)
            old = gear.value(root, card, key)
            if old != value:
                new_gear.setdefault(card, {})[key] = value
                changes.append([row["label"], old, value])

    for key, value in profile["layout"].items():
        order = key.endswith(".order")
        if (not (isinstance(value, list) if order else isinstance(value, dict) and value.keys() == {"show"})
                or not gear._display_ok(key, value)):
            raise Refused("Layout may contain only card order or visibility.")
        layout = new_gear.setdefault("display", {})
        old = layout.get(key, [] if order else {})
        if not gear._display_ok(key, old):
            raise Refused("The current layout is invalid. Reset it before importing.")
        if order:
            if old != value:
                layout[key] = value
                changes.append([key, old, value])
        elif old.get("show", True) != value["show"]:
            layout[key] = {**old, **value}
            changes.append([key, old.get("show", True), value["show"]])

    for name, on in profile["training"].items():
        if name not in OPTIONS or type(on) is not bool:
            raise Refused("Choose on or off for a supported training option.")
        option = OPTIONS[name]
        old = choices.training_on(root, option)
        if old != on:
            new_strategies[option] = {"training": on}
            changes.append(["Claude ideas" if option == choices.CLAUDE else name, old, on])

    for sid, value in profile["strategies"].items():
        defaults, after = _entry(sid, value)
        old = strategies.get(sid, {})
        before = {k: old.get(k, default) for k, default in defaults.items()}
        _entry(sid, before)
        if before != after:
            new_strategies[sid] = {**{k: v for k, v in old.items() if k not in defaults}, **value}
            changes.extend([f"{sid} · {key}", before[key], after[key]]
                           for key in defaults if before[key] != after[key])

    choices.chosen(new_strategies, choices.approvals(root, strategies))
    return new_gear, new_strategies, changes


def transfer(root, body, who):
    if (not isinstance(body, dict) or body.keys() not in ({"profile"}, {"profile", "preview"},
                                                         {"profile", "preview", "confirm_claude"})
            or "preview" in body and not isinstance(body["preview"], str)
            or "confirm_claude" in body and type(body["confirm_claude"]) is not bool):
        raise Refused("Check a settings file before applying it.")
    root = Path(root)
    with _read(root) as (strategies, dashboard):
        try:
            new_gear, new_strategies, changes = _plan(root, body["profile"], strategies, dashboard)
        except Refused:
            raise
        except ValueError as error:
            raise Refused(str(error)) from None
        stamp = choices.digest([body["profile"], strategies, dashboard])
        claude_on = ["Claude ideas", False, True] in changes
        if "preview" not in body:
            return {"changes": changes, "preview": stamp, "claude_notice": CLAUDE_NOTICE if claude_on else None}
        if body["preview"] != stamp:
            raise Refused("Settings changed since the preview. Check the file again.", 409)
        if claude_on and not body.get("confirm_claude"):
            raise Refused("Confirm that training may send your rules and results to Anthropic.")
        if not changes:
            return {"message": "These settings are already in use."}

        # The dashboard file is atomic. The strategy journal recognizes a save that reached its spare copy.
        with gear.logged(root, who, "settings", "Import portable settings", None, len(changes), "action"):
            fresh = not choices.established(root)
            if new_gear != dashboard:
                gear.write_overlay(root, new_gear)
            try:
                if new_strategies != strategies:
                    choices.save(root, new_strategies, who=who)
            except OSError:
                try:
                    saved = choices.load(root)
                except (OSError, ValueError):
                    saved = None
                if saved != new_strategies:
                    if new_gear != dashboard:
                        gear.write_overlay(root, dashboard)
                    # A failed first write can leave a journal entry with no saved choices.
                    if fresh and not any((root / path).exists() for path in (choices.STORE, choices.SPARE)):
                        (root / choices.JOURNAL).unlink(missing_ok=True)
                    raise
            gear.apply(root)
    return {"message": "Settings applied. Strategy and model choices take effect with the next training round."}
