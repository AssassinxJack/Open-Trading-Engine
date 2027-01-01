"""Resolve a selected Demo account into deterministic Live settings and check that Live can apply its rules."""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from config import EXIT_RULES, LEVERAGES
from tools import demo_accounts, paper_book

MINUTE_MS = 60_000
# Demo's signal code Live can run on its own data at decision time (1m, 5m, 15m and 1H candles; Binance's crowd and
# minute volume; BTC's day candles; Live's own model inputs)
SIGNALS = ("breakout", "accel", "snapback", "bounce", "trend_long", "trend_short", "ema5")
ENTRIES = {60_000: "limit1", 300_000: "limit5"}   # Demo's resting limit (wait_ms) -> Live's post-only limit entry
NO_STOP = "Live needs a stop on the exchange for every position"
LIVE_UNIVERSE = "the coins this account trades in Demo"   # in the approval's fingerprint: the rule, never a list
# The default list for a model pick that uses Live market data. The constant name also serves older Demo starts.
LIVE_COINS = ("BTC", "ETH", "SOL", "ZEC", "XRP", "NEAR")
HOURLY = ("squeeze", "funding_div", "meanrev_trend", "mtf_momentum")
BUNDLE_SUPERSEDED = "B406 bundle superseded after the exam"
BUNDLE_PICK = ("name", "policy_id", "variant_id", "b406_bundle")
REFERENCE_FILE = "b406_reference.json"
CLOSES_FILE = "replay_closes.json"   # Demo's non-price closes of replayed trades, which Live closes too
SELECTOR = ("selector_model", "selector_mode", "selector_policy")
MILK_KEYS = ("milk_cost_bps", "milk_trigger_bps", "milk_lock_bps", "milk_giveback")   # Cow lock, nothing else
LEARNS = {"switch": "each Training round", "smart": "each closed Demo trade"}   # tables an approval cannot pin
_memo: dict = {}


def referenced(cfg):
    """Live replays this account's decisions from Demo's published reference, never computing them itself."""
    return bool(cfg.get("b406_bundle") or cfg.get("selector_model") or cfg.get("replay"))


def replayed(a):
    """Replay published Demo decisions for supported accounts using the stored approval."""
    s = a.get("strategy")
    learned_exits = a.get("b406_bundle") and not (a.get("entry_only") or a.get("replay"))
    return not (learned_exits or a.get("selector_model") or a.get("twin_of") or s in ("grid", "mirror")
                or str(s).upper() == "CMOM")


def own_data(a, control=None):
    """Identify older name-based copies that are now handled through replay.
    Demo still keeps them out of idle retirement as Live sources (paper_lab.idle_retirement_exemptions), as before."""
    if a.get("twin_of"):
        return not referenced(a) and bool(control) and control.get("strategy") != "mirror" and own_data(control)
    return (a.get("strategy") in SIGNALS and a.get("market") == "fut" and a.get("lev") in LEVERAGES
            and (not a.get("wait_ms") or a["wait_ms"] in ENTRIES) and not any(a.get(k) for k in (
                "b406_bundle", "selector_model", "replay", "experiment_id", "policy", "exit_variant", "model")))


def exact_only(a):
    """Live copies this account only as its exact Demo variant (Demo's published trades, or the exact B277
    hourly copy), never through the account path, whose Live-side decision would differ from Demo's."""
    return referenced(a) or replayed(a) or a.get("strategy") in HOURLY


def on_grid(side, stop, target, tick):
    """An hour's stop and target on the exchange tick grid, both toward the entry (the stop only tighter, never
    wider), for Demo's paper position and Live's order alike; executor.exact_stop_problem refuses an off-grid stop.
    No tick known: the levels as they are."""
    from engine.risk.risk import round_to_tick

    if not _number(tick) or tick <= 0:
        return stop, target
    away = "short" if side == "long" else "long"   # round_to_tick(side) moves a stop toward the entry; a target the other way
    return round_to_tick(stop, tick, side), None if target is None else round_to_tick(target, tick, away)


def episode(cfg, inst, side, decision_ms):
    """One replayed trade as Demo and Live both name it: the approval's account generation and fingerprint, the
    coin, side and decision minute. A close Demo publishes for it closes only this very trade on Live."""
    return {"name": cfg["name"], "variant_id": cfg["variant_id"], "policy_id": cfg["policy_id"], "inst": inst,
            "side": side, "decision_ms": int(decision_ms)}


def episode_id(ep):
    return _digest(ep)


def replay_closes(root):
    """{episode id: Demo's reason} of the replayed trades Demo closed for a non-price reason
    (paper_lab.publish_closes). A record whose id is not its own digest is left out."""
    from engine.learning import learned_loop

    out = {}
    for c in learned_loop.read(Path(root) / "logs" / "paper_lab" / CLOSES_FILE).get("closes") or ():
        try:
            if c["id"] == _digest({k: c[k] for k in ("episode", "why", "closed_ms")}) and isinstance(c["episode"], dict):
                out[episode_id(c["episode"])] = str(c["why"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def approval(cfg):
    """The exact approval the user saves for this account, in the page's and the refusals' words."""
    return ("LightGBM selector" if cfg.get("selector_model") else "LightGBM bundle" if cfg.get("b406_bundle")
            else "Demo account")


def why_not(a, control=None):
    """The plain reason Live cannot copy this Demo account (lab.json's account dict) as it is, or None when it can.
    control: a twin's control account (a twin trades its control's entries and exits, plus the opposite close)."""
    if not isinstance(a, dict):
        return "it is not in Demo's books"
    if a.get("round_id"):
        return "it is a whole Compass model: put that on Live as a model, under Saved models"
    if a.get("twin_of"):
        if control is None:
            return "its control account is not in Demo's books"
        if control.get("strategy") == "mirror":
            return "it repeats Live's own trades"
        if referenced(control) or replayed(control):   # shortcut: no such twin exists (paper_lab.TWINS); build if one does
            return "its control is replayed from Demo's published trades, which carry no twin's opposite close"
        return why_not(control)
    s = a.get("strategy")
    if s == "mirror":
        return "it repeats Live's own trades"
    if a.get("market") != "fut":   # Kept, the user's decision to allow it needs a Live spot order path
        return "spot account: Live trades futures only (it has no spot order path yet)"
    if s == "grid":   # Kept, the user's decision to allow it needs a Live no-stop, many-slot order path
        return f"no stop: a grid holds up to 20 buys at once without a stop; {NO_STOP} (no grid order path yet)"
    if str(s).upper() == "CMOM":   # Guard: no Live file names the research module in lower case
        return f"no stop: the weekly CMOM basket holds and resizes its positions without a stop; {NO_STOP}"
    if a.get("lev") not in LEVERAGES:
        return (f"it trades at {a.get('lev')}x; Live's leverage choices are "
                + ", ".join(f"{x}x" for x in LEVERAGES) + " (another needs the owner's word)")
    if a.get("wait_ms") and a["wait_ms"] not in ENTRIES:
        return "Live has no limit entry that rests as long as this account's"
    if a.get("selector_model") and not a.get("selector_policy"):
        return a.get("selector_wait") or "the model selector has no frozen policy yet, so Demo itself takes no trade"
    if replayed(a):   # shortcut: none of these three exists in Demo's books today; each needs its own Live copy first
        if a.get("wait_ms"):   # The limit copy decided on Live's own data; parity needs Demo's rest replayed
            return "its resting limit entry fills in Demo's own book; Live replays only Demo's market entries"
        if s in HOURLY and a.get("milk"):
            return "its hourly B277 exit with a Cow lock has no Live copy"
        if (a.get("experiment") or {}).get("kind") == "selector_b166":
            return "its in-position policy (B166) closes trades every 15 minutes in Demo only"
    return None


def inactive(a):
    """Why this account takes no new trade now, or None. "Demo only" keeps an account off every automatic way to Live. On
    a bundle or a model-adjusted account it says no more than that, so there the user may decide, with a warning."""
    if a.get("blown"):
        return "it lost its money and takes no new trades"
    if a.get("retiring"):
        return "it is being closed and takes no new trades"
    if a.get("drain_only"):
        return "it takes no new trades: it only waits for its last exits"
    if a.get("replacement_waiting"):
        return "it waits for the account it replaces and takes no trades yet"
    if a.get("replacement_disabled"):
        return "Demo has switched it off"
    if a.get("research") or ((a.get("demo_only") or a.get("live_eligible") is False)
                             and not (a.get("b406_bundle") or a.get("replacement_policy"))):
        return "it is a research account for Demo only"
    return None


def _books(out):
    """Demo's books (logs/paper_lab/lab.json), read again only when the file changed; {} without."""
    p = Path(out) / "lab.json"
    try:
        key = (str(p), p.stat().st_mtime_ns)
    except OSError:
        return {}
    if _memo.get("key") != key:
        doc = paper_book.projection(p)
        if not doc:
            return {}
        _memo.update(key=key, accounts={a["name"]: a for a in doc.get("accounts") or []
                                        if isinstance(a, dict) and a.get("name")},
                     coins=[str(m["coin"]).upper() for m in doc.get("markets") or []
                            if isinstance(m, dict) and m.get("coin") and m.get("fut")])
    return _memo


def accounts(out):
    """{name: account} of Demo's books; {} without."""
    return _books(out).get("accounts") or {}


def coins(root):
    """The
    one coin list. Live enters the coins the copied account trades in Demo, which are Demo's own futures markets
    (lab.json), each on Demo's own contract. Nothing else keeps a list: Live's Start, Demo's published trades and the
    page all read this. A coin Live cannot enter is refused by Live's own entry checks and named with its reason in
    logs/live/coins.json (bot.MultiDesk._coin_report)."""
    return list(_books(Path(root) / "logs" / "paper_lab").get("coins") or ())


def account(out, name):
    """(None, the plain reason Live cannot copy this Demo account by name). Since every account that passes
    why_not is exact_only, so Live takes a Demo account only as its exact variant (Put on Live)."""
    books = accounts(out)
    a = books.get(name)
    if a is None:
        return None, "it is not in Demo's books now"
    control = books.get(a.get("twin_of")) if a.get("twin_of") else None
    return None, why_not(a, control) or "Live copies it only as Demo's exact variant (Put on Live), with Demo's own decisions"


def _digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=256)
def _file_digest(path, inode, size, modified_ns, changed_ns):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _file_identity(st):
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _artifact(root, name, role):
    """Only artifacts inside the model store or the experiment's frozen publication belong in this readout."""
    row = {"role": role, "path": None, "sha256": None, "status": "missing"}
    if not name:
        return row
    p = Path(name) if isinstance(name, str) else Path()
    if p.is_absolute() or ".." in p.parts or not (
        p.parts[:1] == ("models",) or p.parts[:3] == ("logs", "paper_lab", "frozen")
    ) or any(word in p.name.lower() for word in ("key", "secret", "token", "api", "settings")):
        return {**row, "status": "invalid"}
    row["path"] = p.as_posix()
    try:
        target = (root / p).resolve()
        folder = root / ("models" if p.parts[0] == "models" else "logs/paper_lab/frozen")
        if folder not in target.parents or target != root / p:
            return {**row, "status": "invalid"}
        st = target.stat()
        if not target.is_file():
            return {**row, "status": "invalid"}
        identity = _file_identity(st)
        sha = _file_digest(target, *identity)
        if _file_identity(target.stat()) != identity:
            return {**row, "status": "changed"}
    except (OSError, ValueError, RuntimeError):
        return row
    return {**row, "sha256": sha, "status": "verified"}


def _model(root, a):
    if not a.get("model"):
        return {"kind": "none", "artifacts": []}
    kind = a.get("model_kind") or "lgb"
    model = a.get("model_path") or (None if a.get("challenger") else "models/lightgbm_all_auto_bodem.txt")
    artifact = _artifact(root, model, "model")
    recorded = a.get("model_hash")
    if recorded and artifact["sha256"] and not artifact["sha256"].startswith(str(recorded)):
        artifact["status"] = "mismatch"
    artifacts = [artifact]
    if artifact["path"]:
        artifacts.append(_artifact(root, str(Path(artifact["path"]).with_suffix(".json")), "model_metadata"))
    if kind == "blend":
        champion = _artifact(root, a.get("champion_path"), "champion")
        artifacts.append(champion)
        if champion["path"]:
            artifacts.append(_artifact(root, str(Path(champion["path"]).with_suffix(".json")), "champion_metadata"))
    return {"kind": kind, "artifacts": artifacts, "recorded_version": recorded}


def hourly_version():
    """Hash the actual shared strategy and opposite-close implementations serving the pin."""
    from engine.strategies import b275_strategies, opposite_exit

    return _digest({m.__name__: _file_digest(Path(m.__file__), *_file_identity(Path(m.__file__).stat()))
                    for m in (b275_strategies, opposite_exit)})


def _exit_policy(root, a):
    name = a.get("strategy")
    if a.get("experiment_id"):
        experiment = a.get("experiment") or {}
        artifacts = []
        for ref in experiment.get("artifacts") or ():
            artifact = _artifact(root, ref.get("path"), ref.get("role"))
            if artifact["sha256"] and artifact["sha256"] != ref.get("sha256"):
                artifact["status"] = "mismatch"
            artifacts.append(artifact)
        return {"kind": "frozen_experiment", "version": a.get("experiment_hash"),
                "variant": experiment.get("exit_variant"), "artifacts": artifacts,
                "recipes": (experiment.get("definition") or {}).get("exit_recipes")}
    if a.get("policy"):
        return {"kind": "frozen_adaptive", "artifacts": [_artifact(root, a["policy"], "exit_policy"),
                                                         _artifact(root, "models/frozen.json", "freeze_registry")]}
    if a.get("exit_variant"):
        return {"kind": "frozen_exit", "variant": a["exit_variant"]}
    if name in HOURLY:
        from engine.strategies.b275_strategies import MAX_HOLD_MINUTES

        stop = ("1 ATR beyond the entry-hour low or high" if name == "funding_div"
                else "1.5 ATR from the entry-hour close" if name == "meanrev_trend"
                else "2 ATR from the entry-hour close")
        return {"kind": "strategy_hourly", "variant": name, "version": "B277", "implementation": hourly_version(),
                "stop": stop,
                "target": "2 ATR from the entry-hour close" if name == "funding_div" else None,
                "break_even": False, "trail": False, "hourly_exit": True, "max_hold_minutes": MAX_HOLD_MINUTES}
    if name in SIGNALS:
        frame = exit_rule(a)
        return {"kind": "signal_plan", "frame": frame, "adopted_position_rule": EXIT_RULES[frame],
                "stop": "Demo signal plan",
                "target": "Demo signal plan", "break_even": "Demo signal plan",
                "trail": False, "time_exit": "Demo signal plan"}
    return {"kind": "strategy_specific", "variant": name}


def _evidence(a, history, board_row=None):
    """"unproven" and "insufficient" are a warning in the confirm popup, never a block: the user decides."""
    loss = -a["realized"] / a["money"] if a.get("money") and (a.get("realized") or 0) < 0 else 0
    row = board_row or {}
    now = row if row.get("since_ms") == a.get("since_ms") else {}   # this generation's only
    down = 1 - now["value"] / now["money"] if now.get("money") and _number(now.get("value")) and now["value"] < now["money"] else 0
    lost = ((f"WARNING, A LOSS: its closed trades lost {loss:.1%}. " if loss else "")
            + (f"WARNING, DOWN {down:.1%} with its open positions counted. " if down else ""))
    if history.get("ready") and not a.get("unproven"):
        return {"status": "proven", "reason": lost + "It passed the paper bar", **({"warning": True} if lost else {})}
    trades = int(now.get("trades") or 0)
    return {"status": "unproven" if a.get("unproven") else "insufficient", "warning": True,
            "reason": lost + "WARNING, not proven: " + ("Demo calls this exact account unproven; " if a.get("unproven") else "")
                      + f"it has {trades} closed trades in Demo"
                      + ("" if history.get("ready") else " and did not pass the paper bar")
                      + (f": {'; '.join(history['facts'])}" if history.get("facts") else "") + ". Real money: the owner decides."}


def _variant_id(a, control):
    return _digest({"name": a["name"], "since_ms": a.get("since_ms"), "experiment_id": a.get("experiment_id"),
                    "control": a.get("twin_of"), "control_since_ms": (control or {}).get("since_ms")})


def _variant(root, a, control, variant_id, board_row, history, source_s, *, accepted=None):
    effective = control or a
    cfg = demo_accounts.config(effective)
    if control:
        cfg["opposite"] = True
    cfg["name"] = a["name"]
    model, exit_policy = _model(root, effective), _exit_policy(root, effective)
    bundle = effective.get("b406_bundle")
    bundle_ok = False
    if bundle and not control:
        from engine.learning import learned_loop

        accepted = {} if accepted is None else accepted
        if bundle not in accepted:
            try:
                accepted[bundle] = bool(learned_loop.evidence(root, bundle)[2])
            except (OSError, ValueError):
                accepted[bundle] = None   # its files do not verify: no pin
        exit_policy = {"kind": "b406", "variant": bundle}
        if accepted[bundle] is not None:   # Show an exam warning during confirmation.
            cfg["b406_bundle"] = bundle
            folder = learned_loop.bundle_path(root, bundle).relative_to(root)
            files = learned_loop.ARTIFACTS[:2] if effective.get("entry_only") else learned_loop.ARTIFACTS
            artifacts = [_artifact(root, str(folder / name), name) for name in files]
            model = {"kind": "lightgbm", "artifacts": artifacts, "recorded_version": bundle}
            bundle_ok = True
    if exit_policy["kind"] == "frozen_experiment":
        frozen_models = [p for p in exit_policy["artifacts"] if p["role"] in ("model", "b166_model")]
        if frozen_models:
            model = {"kind": "frozen", "artifacts": frozen_models}
    selector = not control and effective.get("selector_model") and effective.get("selector_policy")
    if selector:   # Live replays Demo's own decisions of this frozen policy (model, candidate, mode, generation)
        cfg.update({k: effective[k] for k in SELECTOR})
        model = {"kind": "selector", "artifacts": [], "recorded_version": selector["model_version"]}
        exit_policy = {"kind": "selector", "variant": effective["selector_mode"], "version": selector["version"]}
    if not control and replayed(effective):   # Live replays Demo's published trades of this account
        cfg["replay"] = exit_policy["replay"] = True
    exit_policy["opposite"] = bool(cfg.get("opposite"))
    experiment = effective.get("experiment") or {}
    features = (["funding_bps", "oi_1h_pct"] if cfg.get("strategy") == "funding_div" else experiment.get("inputs"))
    settings = {
        "timeframe": cfg.get("bar"), "leverage": cfg.get("lev"), "opposite": bool(cfg.get("opposite")),
        "entry": {"kind": "limit" if cfg.get("wait_ms") else "market", "wait_ms": cfg.get("wait_ms", 0)},
        "filters": {k: cfg[k] for k in ("brake", "against", "trend", "evo") if k in cfg},
        "stop_cap": cfg.get("stop_cap"), "cow_lock": cfg.get("milk"), "features": features,
        "demo_universe": "Demo account markets", "live_universe": LIVE_UNIVERSE,
        "live_protections": ["Live position sizing", "position limits", "daily loss limit", "pause", NO_STOP],
        "control": a.get("twin_of"),
    }
    why = why_not(a, control) or (bundle and not control and not bundle_ok
                                   and "the LightGBM bundle's files could not be verified") or None
    defect = next((f"The {p['role']} artifact is {p['status']}"
                   for p in (*model["artifacts"], *exit_policy.get("artifacts", ())) if p["status"] != "verified"), None)
    blocker = "; ".join(reason for reason in dict.fromkeys((why, defect)) if reason) or None
    admission = blocker
    if admission is None:   # No closed trades or an older board is evidence (a warning), not a block
        admission = inactive(a) or inactive(effective)
        if admission is None and not a.get("since_ms"):
            admission = "The account activation timestamp is missing"
    evidence = _evidence(a, history, board_row)
    if bundle_ok and accepted[bundle] is False:
        said = "the Training exam has not accepted this LightGBM bundle"
        evidence = {**evidence, "status": "unproven", "warning": True,
                    "reason": evidence["reason"].replace("not proven: ", f"not proven: {said}; ", 1) if "not proven: " in evidence["reason"]
                    else f"WARNING: {said}. {evidence['reason']}"}
    row = {"id": variant_id, "label": a["name"], "strategy": a.get("strategy"), "market": a.get("market"),
           "model": model, "exit_policy": exit_policy, "settings": settings, "source_s": source_s,
           "evidence": evidence, "capability": {"supported": blocker is None, "reason": blocker},
           "admission": {"allowed": admission is None, "reason": admission},
           "whole_model": approval_key(a) if a.get("round_id") else None}   # its name under Saved models, for the page
    if (s := effective.get("strategy")) in LEARNS:   # Display the learned strategy without pinning a table.
        row["learning"] = (f"WARNING: {s}'s table keeps learning after approval ({LEARNS[s]}); "
                           "Live follows Demo's current table, not the one approved")
    try:
        row["fingerprint"] = _digest({"id": variant_id, "config": cfg, "model": model, "exit_policy": exit_policy,
                                      "settings": settings})
    except (TypeError, ValueError):
        reason = "The current Demo configuration contains invalid values"
        row.update(fingerprint=None, settings={}, exit_policy={}, model={},
                   capability={"supported": False, "reason": reason}, admission={"allowed": False, "reason": reason})
    return row, cfg


def _selection(root, board, selected=None, *, include_evidence=False):
    root = Path(root).resolve()
    out = root / "logs" / "paper_lab"
    books = accounts(out)
    if board is None:
        board = paper_book.read_json_object(out / "board.json") or {}
    by_name = {r.get("name"): r for r in board.get("accounts") or () if isinstance(r, dict)}
    history = {}
    if include_evidence:
        from tools import paper_bar
        try:
            history = {r["name"]: r for r in paper_bar.numbers(root)}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            history = {}
    try:
        source_s = (out / "lab.json").stat().st_mtime
    except OSError:
        source_s = None
    accepted = {}
    for a in books.values():
        control = books.get(a.get("twin_of"))
        variant_id = _variant_id(a, control)
        if selected is None or variant_id == selected:
            yield _variant(root, a, control, variant_id, by_name.get(a["name"]), history.get(a["name"], {}), source_s,
                           accepted=accepted)


def variants(root, *, board=None, selected=None):
    """Read-only exact Demo variants and their independent execution and evidence states."""
    from engine.learning import learned_loop

    active = learned_loop.active_bundle(root)
    rows = []
    for row, cfg in _selection(root, board, include_evidence=True):
        if cfg.get("b406_bundle") and cfg["b406_bundle"] != active:   # A warning, the user decides
            row["evidence"] = {**row["evidence"], "status": "unproven", "warning": True,
                               "reason": "WARNING: this bundle is not the current Training champion. "
                                         + row["evidence"]["reason"]}
        rows.append(row)
    return {"as_of_s": time.time(), "variants": rows, "saved_approval": saved_start(root),
            "selected": next((row for row in rows if row["id"] == selected), None)}


def _choice_path(root):
    import runlock

    return runlock.lock_path("live", root).with_name("live_next.json")


def saved_choice(root, *, strict=False):
    from engine.learning import learned_loop

    if strict:
        try:
            data = json.loads(_choice_path(root).read_bytes())
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict):
            raise ValueError("Invalid saved Live selection")
        return data
    return learned_loop.read(_choice_path(root))


def choice_revision(choice):
    return choice.get("revision") or _digest(choice)


def launch_request(root):
    from engine.learning import learned_loop

    return learned_loop.read(_choice_path(root).with_name("live_launch.json"))


def _manual_start_path(root):
    return _choice_path(root).with_name("live_manual_start.json")


def prepare_manual_start(root, revision):
    """Issue a new confirmation ID before the user sees the Start prompt."""
    from config import ConfigError
    from engine.learning import learned_loop

    with choice_lock(root):
        saved = saved_choice(root, strict=True)
        if revision != choice_revision(saved) or not saved.get("saved_model"):
            raise ConfigError("The saved Live model selection changed. Review it before Start.")
        ident = uuid4().hex
        learned_loop.write(_manual_start_path(root), {"id": ident, "revision": revision, "state": "pending"})
        return ident


def _require_manual_start(root, revision, ident, state):
    from config import ConfigError
    from engine.core.state import read_json_object

    expected = {"id": ident, "revision": revision, "state": state}
    if not ident or read_json_object(_manual_start_path(root)) != expected:
        raise ConfigError("This Live Start confirmation was already used, replaced or could not be verified. "
                          "Confirm a fresh Live Start on the dashboard.")
    return expected


def register_launch(root, revision, args, *, manual_start_id=None):
    """Bind the latest dashboard Start to its saved revision and exact arguments."""
    from config import ConfigError
    from engine.learning import learned_loop

    with choice_lock(root):
        if revision != choice_revision(saved_choice(root, strict=manual_start_id is not None)):
            raise ConfigError("The saved Live selection changed before Start")
        ident = manual_start_id if manual_start_id is not None else uuid4().hex
        if manual_start_id is not None:
            receipt = _require_manual_start(root, revision, ident, "pending")
            # Claim before publishing launch arguments or invoking the launch callback.
            learned_loop.write(_manual_start_path(root), {**receipt, "state": "claimed"})
        learned_loop.write(_choice_path(root).with_name("live_launch.json"),
                           {"id": ident, "revision": revision, "args_sha256": _digest(args)})
        return ident


def verify_launch(root, request_id, dashboard_args, saved, previous, *, manual=False):
    from config import ConfigError

    request = launch_request(root)
    if request.get("id") != request_id:
        raise ConfigError("A later Live Start superseded this launch")
    if dashboard_args is not None and (request.get("revision") != choice_revision(saved)
            or request.get("args_sha256") != _digest(dashboard_args)
            or previous.get("launch_request") == request_id and previous.get("launch_source") == "cli"):
        raise ConfigError("The confirmed Live Start request changed before startup")
    if (dashboard_args is not None and previous.get("launch_request") == request_id
            and (manual or (saved.get("saved_model") or {}).get("kind") == "compass")):
        raise ConfigError("This Live Start was already used. Confirm a fresh Live Start on the dashboard.")
    if manual:
        if dashboard_args is None:
            raise ConfigError("This Live Start is missing dashboard confirmation.")
        _require_manual_start(root, choice_revision(saved), request_id, "claimed")


@contextmanager
def choice_lock(root):
    import runlock

    fd = runlock.acquire(_choice_path(root).with_suffix(".lock"), attempts=5)
    if fd is None:
        raise OSError("the Live selection is being changed")
    try:
        yield
    finally:
        runlock.release(fd)


def save_choice(root, choice, *, expected=None, action=None):
    """Keep displaced approvals in the same atomic write as the next selection."""
    from engine.learning import learned_loop

    with choice_lock(root):
        saved = saved_choice(root, strict=True) if expected is not None else saved_choice(root)
        if expected is not None and expected != choice_revision(saved):
            from config import ConfigError

            raise ConfigError("The saved Live selection changed. Refresh and review it again.")
        next_ref = _saved_reference(choice)
        pending = {}
        for ref in (*waiting_references(saved, running_choice(root)), _saved_reference(saved)):
            if ref and ref != next_ref:
                pending[ref["variant_id"], ref["policy_id"]] = ref
        choice = {**choice, "revision": uuid4().hex}
        if action or saved.get("model_history"):
            previous = {k: v for k, v in saved.items() if k not in (
                "model_history", "previous_choice", "revision", "handoff_id", "retained")}
            event = {"action": action or "replace", "by": "owner", "at_ms": int(time.time() * 1000),
                     "from": choice_revision(saved), "to": choice["revision"],
                     "model": (choice.get("saved_model") or {}).get("model"),
                     "version": (choice.get("saved_model") or {}).get("version")}
            choice.update(previous_choice=previous, model_history=[*saved.get("model_history", []), event])
        if pending:
            choice = {**choice, "handoff_id": uuid4().hex, "retained": list(pending.values())}
        from engine.learning import strategy_choices   # only here: heavy, and Live itself never saves a choice

        key = (choice.get("variant") or {}).get("id") or (choice.get("saved_model") or {}).get("model")
        from engine.demo import round_accounts

        switch = "model" if key and str(key).startswith(round_accounts.HOME.as_posix() + "/") else "demo"   # as Demo does
        choice["approved_off"] = {**(saved.get("approved_off") or {}),
                                  **({key: sorted(strategy_choices.demo_off(root, switch))} if key else {})}
        learned_loop.write(_choice_path(root), choice)


def _approved_account(root, id, fingerprint):
    choice = saved_choice(root)
    if choice.get("variant") == {"id": id, "fingerprint": fingerprint}:
        return choice.get("bundle_account")
    return None


def resolve_variant(root, id, fingerprint, *, board=None, approved=None):
    """Verify an exact fingerprint independently of the current Training selection."""
    if not isinstance(id, str) or not id or not isinstance(fingerprint, str) or not fingerprint:
        return None, "The exact Demo selection or fingerprint is missing"
    root = Path(root).resolve()
    pair = next(_selection(root, board, id), None)
    books = accounts(root / "logs" / "paper_lab")
    snapshot = approved or _approved_account(root, id, fingerprint)
    if isinstance(snapshot, dict) and snapshot.get("b406_bundle") and _variant_id(snapshot, None) == id:
        current = books.get(snapshot["name"])
        if current is None:
            from engine.learning.paper_experiments import Registry, account_id

            retired = Registry(root / "logs" / "paper_lab").latest.get(account_id(snapshot), {})
            superseded = (retired.get("status") == "retired" and retired.get("reason") == BUNDLE_SUPERSEDED
                          and retired.get("started_ms") == snapshot.get("since_ms"))
        else:
            superseded = current.get("drain_only") and current.get("retire_reason") == BUNDLE_SUPERSEDED
        if superseded and (current is None or _variant_id(current, None) == id):
            saved = snapshot if current is None else {**current, "drain_only": False}
            pair = _variant(root, saved, None, id, None, {}, None)
    if pair is None:
        return None, "The selected Demo account generation is unavailable"
    row, cfg = pair
    if fingerprint != row["fingerprint"]:
        return None, "The selected Demo configuration or artifact changed; preview it again"
    if not row["admission"]["allowed"]:
        return None, row["admission"]["reason"]
    if referenced(cfg):
        cfg["bundle_account"] = _snapshot(books.get(cfg["name"]) or snapshot)
    return {**cfg, "variant_id": id, "policy_id": row["fingerprint"],
            "exact_hourly": not referenced(cfg) and _exact_hourly(cfg),
            "hourly_version": row["exit_policy"].get("implementation")}, None


def _exact_hourly(cfg):
    return (cfg.get("strategy") in HOURLY and cfg.get("market") == "fut" and cfg.get("bar") == "1H"
            and cfg.get("lev") in LEVERAGES and not any(cfg.get(k) for k in (
                "model", "wait_ms", "policy", "experiment_id", "exit_variant", "milk", "stop_cap", "b406_bundle",
                "brake", "against", "trend", "evo")))


def new_variant(root, id, fingerprint):
    """Only the current accepted Training bundle can be picked for a new approval."""
    from engine.learning import learned_loop

    cfg, why = resolve_variant(root, id, fingerprint)
    if cfg and referenced(cfg):   # A bundle that is not the champion is a warning in the popup, not a block
        account = accounts(Path(root) / "logs" / "paper_lab").get(cfg["name"])
        if account and account.get("model_fault"):
            return None, f"Demo cannot use its model now: {account['model_fault']}"
        if not reference_active(account, cfg):
            return None, "The exact Demo account is unavailable for new approval"
        from engine.demo import account_removal

        if any((r["name"], r["since_ms"]) == (account["name"], account.get("since_ms")) and r["asked_ms"] != account.get("removal_refused_ms")
               for r in account_removal.requests(root)):
            return None, "it is being deleted"
    return cfg, why


def has_bundle_approval(root, cfg):
    snapshot = cfg.get("bundle_account")
    return bool(snapshot and _approved_account(root, cfg["variant_id"], cfg["policy_id"]) == snapshot)


def running_choice(root, directory=None):
    from engine.learning import learned_loop

    out = Path(directory) if directory is not None else Path(root) / "logs" / "live"
    return learned_loop.read(out / "b406_pick.json")


@contextmanager
def selection_gate(root, directory, flat, observed_ms, pid, *, manual=False):
    """Resolve and commit a Live selection while the same lock excludes new approvals."""
    from engine.learning import learned_loop

    with choice_lock(root):
        saved, previous = saved_choice(root, strict=manual), running_choice(root, directory)

        def commit(selection, *, release_saved=False, manual_request=None):
            pending = release_saved and waiting_references(saved, previous)
            if (previous.get("identity") != selection["identity"] or pending) and not flat():
                return False
            handoff_id = (saved.get("handoff_id") or previous.get("handoff_id")) if release_saved else previous.get("handoff_id")
            selected_revision = choice_revision(saved) if release_saved else None
            if manual:
                receipt = _require_manual_start(root, selected_revision, manual_request, "claimed")
                # The running selection is a separate projection and may be damaged after startup.
                learned_loop.write(_manual_start_path(root), {**receipt, "state": "used"})
            learned_loop.write(Path(directory) / "b406_pick.json",
                               {**selection, "handoff_id": handoff_id, "applied_revision": selected_revision,
                                "observed_ms": observed_ms, "pid": pid})
            return True

        yield saved, previous, commit


def account_pin(cfg):
    return _digest(cfg)


def start_selection(cfg, model, policy):
    """A stable identity for the confirmed account, model pick or configured desk."""
    if cfg.get("variant_id"):
        pick = binding(cfg)
        kind = "exact"
    elif cfg:
        pick = {"name": cfg["name"], "variant_id": cfg.get("copy_generation"), "policy_id": account_pin(cfg)}
        kind = "account"
    elif model:
        parts = {k: model.get(k) for k in ("model", "file", "kind", "champion", "version", "strategies", "accounts")}
        pick = {"name": parts["model"], "policy_id": _digest(parts), "model": parts["model"], "strategies": parts["strategies"]}
        if model.get("manual_profile"):
            pick.update(version=model["version"], profile=model["manual_profile"])
        kind = "model"
    else:
        pick = {"name": "Live Start configuration", "policy_id": _digest(policy)}
        kind = "configured"
    same = pick
    if kind == "model" and model.get("engine"):   # Another month or build of the same publication is no other model: its open trades stay its own
        same = {"model": model["model"], "publication": model["publication"], "profile": model["manual_profile"]}
    identity = {"kind": kind, "fingerprint": _digest([same, policy])}
    return {"identity": identity, "start_identity": identity, "pick": pick, "start_pick": pick,
            "bundle_account": cfg.get("bundle_account")}


def follow_selection(start, follow):
    selection = {**start, "identity": start["start_identity"], "pick": start["start_pick"], "follow": follow}
    if follow and follow.get("id"):
        policy = {k: follow.get(k) for k in ("id", "name", "exit", "settings")}
        selection.update(identity={"kind": "follow", "fingerprint": _digest([start["start_identity"], policy])},
                         pick={"name": follow["name"], "variant_id": follow["id"], "policy_id": _digest(policy)},
                         follow=follow)
    return selection


def binding(cfg):
    return {key: cfg.get(key) for key in BUNDLE_PICK}


def approval_key(a):
    """What an approval names a Demo account by: its exact generation, or a Compass round's publication."""
    if a.get("round_id"):
        from engine.demo import round_accounts

        return (round_accounts.HOME / f"{a['experiment_id']}.json").as_posix()
    return _variant_id(a, None)


def approved_off(root):
    """{approval: strategies switched off when the user approved it} of what is saved, waiting or running for Live. Such a
    strategy stays out there after a later "on" for Demo, until he approves again: nothing reaches Live by a switch."""
    saved, running = saved_choice(root, strict=True), running_choice(root)
    live = {key for key, _ in retained_references(root)}
    live |= {(doc.get("saved_model") or {}).get("model") for doc in (saved, saved.get("previous_choice") or {})}
    live.add((running.get("pick") or {}).get("model"))
    return {key: frozenset(off) for key, off in (saved.get("approved_off") or {}).items() if key in live}


def _snapshot(account):
    return {**demo_accounts.config(account), "since_ms": account.get("since_ms"),
            "b406_bundle": account.get("b406_bundle"),
            **({k: account.get(k) for k in SELECTOR} if account.get("selector_model") else {}),
            **({"replay": True, "experiment_id": account.get("experiment_id")} if replayed(account) else {})}


def _reference_choice(variant, snap):
    if isinstance(variant, dict) and isinstance(snap, dict) and snap.get("name") and referenced(snap):
        if variant.get("id") == _variant_id(snap, None) and variant.get("fingerprint"):
            return {"name": snap["name"], "variant_id": variant["id"], "policy_id": variant["fingerprint"],
                    "b406_bundle": snap.get("b406_bundle"), "bundle_account": snap}
    return None


def _saved_reference(doc):
    return _reference_choice(doc.get("variant"), doc.get("bundle_account"))


def saved_reference(root):
    return _saved_reference(saved_choice(root))


def waiting_references(saved, running):
    """Release displaced approvals only after the receipt for this handoff is committed."""
    ident = saved.get("handoff_id")
    if not ident or ident == running.get("handoff_id"):
        return []
    return saved.get("retained") or []


def matches_choice(saved, cfg, model_pick):
    if saved.get("saved_model") or (model_pick or {}).get("manual_profile"):
        return bool(model_pick and model_pick == saved.get("saved_model"))
    if cfg.get("b406_bundle") or saved.get("bundle_account"):
        ref = _saved_reference(saved)
        return bool(ref and binding(cfg) == binding(ref) and cfg.get("bundle_account") == ref["bundle_account"])
    if variant := saved.get("variant"):
        return variant == {"id": cfg.get("variant_id"), "fingerprint": cfg.get("policy_id")}
    if name := saved.get("account"):
        return name == cfg.get("name") and saved.get("account_pin") in (None, account_pin(cfg))
    return bool(model_pick and saved.get("pick") == {key: model_pick.get(key) for key in ("model", "strategies")}
                and ("model_version" not in saved or saved["model_version"] == model_pick.get("version")))


def retained_references(root):
    """Keep saved, displaced and confirmed references through a stopped handoff."""
    saved = saved_choice(root)
    doc = running_choice(root)
    pick = doc.get("pick") or {}
    running = _reference_choice({"id": pick.get("variant_id"), "fingerprint": pick.get("policy_id")},
                                doc.get("bundle_account"))
    refs = (*waiting_references(saved, doc), _saved_reference(saved), _saved_reference(saved.get("previous_choice") or {}), running)
    return {(ref["variant_id"], ref["policy_id"]): ref for ref in refs if ref}


def reference_matches(account, cfg):
    return bool(account and _snapshot(account) == cfg.get("bundle_account")
                and _variant_id(account, None) == cfg["variant_id"])


def reference_active(account, cfg):
    return reference_matches(account, cfg) and not account.get("model_fault") and inactive(account) is None


def approved_protection(root, cfg):
    """Verify the held account independently when its paper book is unavailable."""
    snapshot = cfg.get("bundle_account")
    if not snapshot or not reference_matches(snapshot, cfg):
        return None
    root = Path(root).resolve()
    current = accounts(root / "logs" / "paper_lab").get(cfg["name"])
    account = current or snapshot
    if not reference_matches(account, cfg):
        return None
    if account.get("retire_reason") == BUNDLE_SUPERSEDED:
        account = {**account, "drain_only": False}
    row, checked = _variant(root, account, None, cfg["variant_id"], None, {}, None)
    if row["admission"]["allowed"] and row["fingerprint"] == cfg["policy_id"]:
        return {**checked, **binding(cfg), "bundle_account": snapshot}
    return None


def start_variant(root, id, fingerprint):
    cfg, why = resolve_variant(root, id, fingerprint)
    saved = saved_reference(root)
    if saved and (saved["variant_id"], saved["policy_id"]) == (id, fingerprint):
        cfg = approved_protection(root, saved)
        return (cfg, None) if cfg else (None, f"The saved {approval(saved['bundle_account'])} or its exact account "
                                              "could not be verified")
    if cfg and referenced(cfg):
        return None, f"Use Put on Live to approve this exact {approval(cfg)} before Start."
    return cfg, why


def saved_start(root):
    doc = saved_choice(root)
    variant = doc.get("variant")
    if not isinstance(variant, dict):
        return None
    cfg, why = start_variant(root, variant.get("id"), variant.get("fingerprint"))
    ref = saved_reference(root)
    account = accounts(Path(root) / "logs" / "paper_lab").get(ref["name"]) if ref else None
    return {**variant, "label": doc.get("name"), "allowed": bool(cfg), "reason": why,
            "bundle": ref["b406_bundle"] if ref else None,
            "selector": ((ref or {}).get("bundle_account", {}).get("selector_policy") or {}).get("version"),
            "reference_active": reference_active(account, ref) if ref else None}


def timing_key(side, opened):
    return f"{side}:{opened}"


def reference_frame(inst, cutoff, candle, parity):
    return {"inst": inst, "cutoff_ms": cutoff, "candle": {key: candle[key] for key in ("ts", "o", "h", "l", "c")},
            "accounts": parity}


def reference_record(frame, cfg, action, inputs, episode=None):
    """Bind the paper and Live decision records to their actual closed inputs."""
    record = {"inst": frame["inst"], "cutoff_ms": frame["cutoff_ms"], "candle": frame["candle"],
              "binding": binding(cfg), "action": action, "inputs": inputs, "episode": episode}
    return {**record, "id": _digest(record)}


def read_reference(root, cfg, cutoff, now):
    from engine.learning import learned_loop

    out = Path(root) / "logs" / "paper_lab"
    if not reference_active(accounts(out).get(cfg["name"]), cfg):
        return {}
    doc = learned_loop.read(out / REFERENCE_FILE)
    made = doc.get("published_ms")
    if doc.get("cutoff_ms") != cutoff or type(made) is not int or not cutoff <= made <= now < cutoff + MINUTE_MS:
        return {}
    raw_frames = doc.get("frames")
    if not isinstance(raw_frames, dict):
        return {}
    frames = {}
    for inst, frame in raw_frames.items():
        try:
            if frame["inst"] != inst or frame["cutoff_ms"] != cutoff or frame["candle"]["ts"] != cutoff - MINUTE_MS:
                continue
            ref = frame["accounts"][cfg["name"]]
            if ref["binding"] != binding(cfg):
                continue

            def consistent(record, episode):
                check = reference_record(frame, cfg, record["action"], record["inputs"], episode)
                return all(record.get(key) == value for key, value in check.items())

            entry = ref["entry"]
            if not consistent(entry, None):
                entry = None
            elif entry["action"] == "trade":
                own = entry["candidate"]
                plan = own["exit_at"]
                if (own["signal_id"] != entry["id"] or own["inst_id"] != inst or own["decision_ms"] != cutoff
                        or own["action"] != "trade" or own["side"] != entry["inputs"]["side"]):
                    entry = None
                elif cfg.get("replay") or not cfg.get("b406_bundle"):   # Use the frozen exit under the approved policy.
                    entry = entry if (plan == entry["inputs"]["plan"] and (not cfg.get("selector_model") or
                                      entry["inputs"]["policy"] == cfg["selector_policy"]["version"])) else None
                elif ((trade := plan["b406_trade"])["bundle"] != cfg["b406_bundle"] or trade["account"] != cfg["name"]
                        or trade["decision_ms"] != cutoff or trade["parity_id"] != entry["id"]
                        or trade["features"] != entry["inputs"]["features"]
                        or trade["entry_inputs"] != entry["inputs"]["market"]
                        or {k: v for k, v in plan.items() if k != "b406_trade"} != entry["inputs"]["plan"]):
                    entry = None
            timing = {key: record for key, record in ref["timing"].items()
                      if record.get("action") in ("hold", "close") and consistent(record, key)}
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        frames[inst] = {**frame, "accounts": {cfg["name"]: {**ref, "entry": entry, "timing": timing}}}
    return frames


def launch_projection(cfg, root):
    """The exact values both the server and the bot validate for a separately confirmed start."""
    return {"name": cfg["name"], "strategy": cfg["strategy"], "exit_rule": exit_rule(cfg),
            "leverage": cfg["lev"], "entry": entry(cfg), "coins": coins(root),
            "opposite": bool(cfg.get("opposite")), "policy_id": cfg["policy_id"]}


def entry(cfg):
    """Live's entry choice for the account: its resting limit, else at the market."""
    return ENTRIES.get(cfg.get("wait_ms"), "market")


def exit_rule(cfg):
    """Live's exit rule of the account's candle size: only the desk's frame (positions it adopts); every copied entry
    carries the account's own exit plan (plan())."""
    return {"15m": "atr_15m", "5m": "atr_5m"}.get(cfg.get("bar") or "1H", "atr_1u")


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def plan(cfg, e):
    """The entry's exit plan for Live's risk manager (bot.VersionRisk), from Demo's exit of this signal for this account
    (paper_lab.exit_for: stop, target, stop-to-entry as fractions of the fill, time limit in minutes): Demo's
    open_position does the same (the stop cap, the Cow lock). None without a stop above zero: then no entry."""
    replay = cfg.get("replay") and isinstance(e, dict)
    if replay and "exact_b277" in e:   # The hour's own levels, run as the exact hourly copy runs them
        x = e["exact_b277"]
        ok = (isinstance(x, dict) and x.get("strategy") == cfg.get("strategy") and x.get("side") in ("long", "short")
              and all(_number(x.get(k)) for k in ("stop", "cutoff_ms", "deadline_ms"))
              and (x.get("target") is None or _number(x["target"])))
        return {"version_id": f"copy:{cfg['name']}", "name": cfg["name"], "exact_b277": {
            **x, "policy_id": cfg["policy_id"], "implementation": hourly_version()}} if ok else None
    if cfg.get("selector_model") or replay and "frozen_atr" in e:   # Use Demo's frozen rule, ATR, and target.
        ok = (isinstance(e, dict) and e.get("exit_rule") in EXIT_RULES and e.get("stop_mode") == "atr"
              and e.get("atr_bar") in ("1m", "5m", "15m", "1H") and e.get("sr_lookback") == 0
              and all(_number(e.get(k)) for k in ("frozen_atr", "atr_take_profit_mult"))
              and e["frozen_atr"] > 0 and e["atr_take_profit_mult"] >= 0)
        return {**e, "version_id": f"copy:{cfg['name']}"} if ok else None   # no valid frozen exit: no entry
    if not isinstance(e, dict) or not all(_number(e.get(k)) for k in ("stop", "tp", "be")):
        return None
    stop = min(e["stop"], cfg["stop_cap"]) if _number(cfg.get("stop_cap")) else e["stop"]
    if not stop > 0:
        return None
    out = {"version_id": f"copy:{cfg['name']}", "name": cfg["name"], "exit_rule": exit_rule(cfg), "stop_mode": "pct",
           "initial_stop_pct": stop, "take_profit_pct": e["tp"], "breakeven_trigger_pct": e["be"],
           "trail_activation_pct": 1000.0,   # Demo never trails
           "max_hold_minutes": e["hold_min"] if _number(e.get("hold_min")) and e["hold_min"] > 0 else 0}
    if (pin := cfg.get("b406_bundle")) and not replay:
        trade = e.get("b406_trade")
        if not isinstance(trade, dict) or trade.get("bundle") != pin or trade.get("account") != cfg["name"]:
            return None
        out["b406_pick"] = {key: cfg[key] for key in ("name", "policy_id", "variant_id", "b406_bundle")}
        out["b406_trade"] = trade
    # The same milk_stop in Demo (paper_lab) and Live (risk.compute_required_stop); use the trade's own lock,
    # its four keys only
    out.update({k: v for k, v in ((e.get("milk") if replay else cfg.get("milk")) or {}).items() if k in MILK_KEYS})
    return out


def rows(cfg, lines, now_ms):
    """Live's entry rows for the copied account's trades (Live's scan row shape), each with its exit plan."""
    out = []
    for x in lines:
        exact = x.get("exact_b277")
        p = ({"version_id": f"copy:{cfg['name']}", "name": cfg["name"], "exact_b277": exact}
             if cfg.get("exact_hourly") and exact and exact.get("policy_id") == cfg.get("policy_id")
             else None if cfg.get("exact_hourly") else plan(cfg, x.get("exit_at")))
        score = x.get("score")
        if x.get("action") != "trade" or p is None or not _number(score):
            continue
        if cfg.get("variant_id") and referenced(cfg) and (cfg.get("replay") or not cfg.get("b406_bundle")):   # Demo's close finds it
            p = {**p, "replay_episode": episode(cfg, x["inst_id"], x["side"], x["decision_ms"])}
        out.append({**({"rank": x["rank"]} if _number(x.get("rank")) else {}),   # Demo's own entry order
                    "signal_id": x["signal_id"], "inst_id": x["inst_id"], "action": x["side"].upper(), "score": score,
                    "raw_score": x["raw_score"] if _number(x.get("raw_score")) else score, "strategy": x["strategy"],
                    "reason": f"copies Demo account {cfg['name']} (B323)", "candle_ts": x["decision_ms"] - MINUTE_MS,
                    "ts": int(now_ms), "copy": cfg["name"], "components": {"exit": p}})
    return out


def signals(lines):
    """Every signal of the account's strategy this minute (taken or left by its filters), as Live's opposite close asks
    them: Demo's opposite account closes on its strategy's signal before any account filter."""
    return [{"inst_id": x["inst_id"], "strategy": x["strategy"], "action": x["side"].upper(),
             "candle_ts": x["decision_ms"] - MINUTE_MS, "signal_id": x["signal_id"]} for x in lines]
