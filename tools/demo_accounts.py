"""Bind a Demo account only while flat, preserve evidence by policy version, and check exit parity before the account can qualify for Live."""
from __future__ import annotations

import json
from pathlib import Path

from config import EXIT_RULES
from state import atomic_write
from tools import demo_equity, manifest

BINDINGS = "account_bindings.json"   # in logs/paper_lab
KEYS = ("name", "strategy", "market", "lev", "bar", "model", "brake", "against", "trend", "evo", "wait_ms", "milk",
        "stop_cap", "policy", "opposite", "strategies")
BOUND = ("id", "policy_hash", "frozen_ms", "started_ms")
ATR_RULES = {"1H": "atr_1u", "15m": "atr_15m", "5m": "atr_5m"}   # paper_lab.ATR_RULES: Demo's candle size -> Live's rule
DEMO_MAX_STOP = 0.06   # paper_lab.MAX_STOP (a test keeps them equal): Demo never sets a stop further than this


def normal(a):
    # An unproven challenger account is never a Live candidate
    return (not a.get("experiment_id") and not a.get("twin_of") and not a.get("unproven")
            and a.get("strategy") not in ("grid", "mirror"))


def config(a):
    """The account's full decision config: everything that decides what it takes and how it exits."""
    return {k: a[k] for k in KEYS if k in a}


def exit_parity(rule, desk=None):
    """Why Live would close this rule's routed trades differently from Demo, or None when it closes them alike.
    desk: Live's risk config (its approved caps and time exit); None checks the rule alone."""
    r = EXIT_RULES.get(rule) or {}
    if r.get("stop_mode") != "atr" or not r.get("atr_init_mult") or not r.get("atr_take_profit_mult"):
        return f"{rule} is not an ATR stop-and-target rule as Demo runs it"
    if set(r) & {"milk_cost_bps", "sr_lookback", "sr_tp_atr", "first_stop_cap_pct", "max_hold_minutes", "auto_rules"}:
        return f"{rule} has a lock, level target, cap or time limit Demo does not run"
    if float(r.get("atr_trail_activation_mult", 3.0)) < float(r["atr_take_profit_mult"]):
        return f"{rule} trails before its target in Live; Demo never trails"
    if desk is None:
        return None
    if float(desk.get("max_hold_minutes") or 0) > 0:
        return f"Live closes after {desk['max_hold_minutes']} minutes; Demo has no time limit"
    if desk.get("first_stop_cap_pct"):
        return f"Live caps the first stop at {float(desk['first_stop_cap_pct']):.2%}; Demo at {DEMO_MAX_STOP:.0%}"
    try:
        cap = float(desk.get("initial_stop_pct"))
    except (TypeError, ValueError):
        return "Live's first-stop cap cannot be read"
    if cap != DEMO_MAX_STOP:
        return f"Live caps the first stop at {cap:.2%}; Demo at {DEMO_MAX_STOP:.0%}"
    return None


def route_rule(cfg):
    """(Live's exit rule, None) when Live can run this account's decisions with an exchange stop, or (None, why not)."""
    s = cfg.get("strategy")
    why = ("a spot account: Live trades futures" if cfg.get("market") != "fut"
           else "decides from Demo's own learned table, which Live cannot read at decision time" if s == "smart"
           else "its cells may pick the Cow exit, which Live runs on another base rule" if s == "switch"
           else "its exit is the signal's own stop, target and time limit, not a Live exit rule" if s not in ("breakout", "accel")
           else "the one-model filter needs a B41 exam of this exact account" if cfg.get("model")
           else "it enters with a resting limit order" if cfg.get("wait_ms")
           else "its Cow exit runs on the 1-hour ATR rule in Demo, Live's cow_milker on auto_bodem"
           if cfg.get("milk") or cfg.get("stop_cap")
           else None if ATR_RULES.get(cfg.get("bar") or "1H") in EXIT_RULES else "no Live exit rule for its candle size")
    why = why or exit_parity(ATR_RULES[cfg.get("bar") or "1H"])
    return (None, why) if why else (ATR_RULES[cfg.get("bar") or "1H"], None)


def path(out):
    return Path(out) / BINDINGS


def load(out):
    """The bindings file, an empty one when there is none yet, or None when it cannot be read (Live then cannot verify
    a binding and routes nothing new)."""
    try:
        doc = json.loads(path(out).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema": 1, "markets": [], "accounts": {}}
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("accounts"), dict) else None


def read(out):
    return load(out) or {"schema": 1, "markets": [], "accounts": {}}


def active(out):
    """{name: record} of the bound accounts Demo still runs."""
    return {n: r for n, r in read(out)["accounts"].items() if r.get("status") == "active"}


def policy(cfg, markets, rule, recipe, rules=None):
    """What one account version decides with: its config, the markets it watches, its exit recipe and (round 7) the
    rest that decides its trades and their costs (rules: paper_lab.decision_rules: the model file or "no model", the
    decision clock, fees, slippage and funding mode)."""
    return {"config": cfg, "markets": markets, "exit": rule, "recipe": recipe, "rules": rules}


def ids(pol, started_ms):
    """(id, policy hash): the hash is the policy's; the id also holds the activation's start."""
    return manifest.digest({**pol, "started_ms": started_ms})[:20], manifest.digest(pol)[:16]


def _policy_of(record):
    rule = record.get("exit")
    return policy(record.get("config"), record.get("markets"), rule,
                  ((record.get("definition") or {}).get("exit_recipes") or {}).get(rule), record.get("rules"))


def binding(record, asof_ms=None):
    """Binding of a bound account, checked: id and policy hash are its config's, markets' and exit recipe's
    (and the id its start's), the window lies after the freeze. Raises ValueError, as
    demo_live_shadow._binding."""
    vid, h = ids(_policy_of(record), record.get("started_ms"))
    times = [record.get(k) for k in ("frozen_ms", "started_ms")] + ([asof_ms] if asof_ms is not None else [])
    if not (record.get("id") == vid and record.get("policy_hash") == h and record.get("source") == "account"):
        raise ValueError("account binding does not match its config")
    if not all(type(t) is int and t > 0 for t in times) or record["frozen_ms"] > record["started_ms"] or (
            asof_ms is not None and asof_ms <= record["started_ms"]):
        raise ValueError("invalid prospective Demo window")
    return {k: record[k] for k in BOUND}


def technical(record, bound):
    """The technical gate of an account: Live can run its exit with an exchange stop (route_rule), bound to it."""
    rule, why = route_rule(record.get("config") or {})
    if rule is None or rule != record.get("exit"):
        return None
    return {"status": "passed", "binding": bound, "evidence_id": manifest.digest([bound, record["config"], rule]),
            "at_ms": bound["started_ms"]}


def mark(out, lab, px, now, equity, rules=None):
    """After a durable save of Demo's books: retire the binding of an account whose config, markets, exit or decision
    rules changed, bind each routable normal account that has no binding for its current version (when it is flat and
    its equity is known), then append one mark to its anchored history. equity(acct, px, now); rules(acct): its
    decision rules (paper_lab.decision_rules). Round 7: a restart with nothing changed finds the same policy hash and
    resumes the same record; any change starts a new one, and the old one's gains stay its own history.  an
    unreadable bindings file is never rewritten (its ids and histories would restart): ValueError, Demo logs it."""
    doc = load(out)
    if doc is None:
        raise ValueError(f"{path(out).name} is unreadable; kept as it is, nothing bound or marked until it reads again")
    seen, new = set(), []
    markets = [{k: m.get(k) for k in ("coin", "fut", "spot")} for m in lab.get("markets") or []]
    changed = doc.get("markets") != markets
    doc["markets"] = markets
    for a in lab.get("accounts") or []:
        if not normal(a) or a.get("blown") or a.get("retiring"):   # Retiring ends its binding, as blown
            continue
        cfg = config(a)
        rule, _why = route_rule(cfg)
        if rule is None:
            continue
        seen.add(a["name"])
        pol = policy(cfg, markets, rule, dict(EXIT_RULES[rule]), rules(a) if rules else None)
        h, rec = manifest.digest(pol)[:16], doc["accounts"].get(a["name"])
        if rec is not None and rec.get("status") == "active":
            if rec.get("policy_hash") == h:
                demo_equity.mark(out, rec, a, equity(a, px, now), now)
                continue
            rec.update(status="replaced", ended_ms=now)   # its evidence ends here, bound or not yet bound anew
            changed = True
        eq = equity(a, px, now)
        if eq is None or a.get("positions") or a.get("orders"):
            continue   # bound at a later save, once it is flat with a known equity
        vid, h = ids(pol, now)
        rec = {"id": vid, "policy_hash": h, "frozen_ms": now, "started_ms": now, "source": "account",
               "kind": "account", "name": a["name"], "strategy": cfg["strategy"], "status": "active", "config": cfg,
               "markets": markets, "exit": rule, "rules": pol["rules"], "start_balance": eq, "capital": {"money": a.get("money")},
               "trades_at_binding": a.get("trades", 0),
               "definition": {"strategy": cfg["strategy"], "exit_recipes": {rule: pol["recipe"]}}}
        doc["accounts"][a["name"]], changed = rec, True
        new.append(rec)
    for name, rec in doc["accounts"].items():
        if name not in seen and rec.get("status") == "active":
            rec.update(status="gone", ended_ms=now)
            changed = True
    if changed:
        path(out).parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path(out), json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
    for rec in new:   # seq 0 after the binding is durable
        demo_equity.start(out, rec, rec["start_balance"], rec["trades_at_binding"])
    return doc


def said(report, bindings, lab_accounts, now_ms=None, markets=None, rules=None):
    """One engine-map line: each normal account's Live-check verdict and its first gap. evidence only, so
    the line ends with the routing state of every normal account (not built yet). A malformed report row, one for
    another binding than Demo's current one, or one with an old cutoff (now_ms) is never shown as qualified
    (b240_eligibility.row_problem). a verdict is shown only for an active binding of the account's
    current config (its policy hash recomputed from Demo's books now), with the time its evidence runs to. review
    6: from Demo's current book only: its markets (markets: lab.json's; the bindings file's copy only when none is
    given) and each account's state (a blown or retiring account is never shown with a verdict).  rules(acct)
    recomputes its decision rules from the current book (paper_lab.decision_rules), so a fee or model change shows at
    once; bindings None (an unreadable file) is said as such."""
    import time
    from tools.b240_eligibility import ROUTE, row_problem
    if bindings is None:
        return f"the bindings file is unreadable: kept as it is, nothing bound or judged until it reads again. {ROUTE}"
    rows = (report or {}).get("versions") or {}
    now_markets = ([{k: m.get(k) for k in ("coin", "fut", "spot")} for m in markets] if markets is not None
                   else bindings.get("markets") or [])
    parts = []
    for a in lab_accounts:
        if not normal(a):
            continue
        if a.get("blown") or a.get("retiring"):
            parts.append(f"{a['name']}: {'blown' if a.get('blown') else 'retiring'} in Demo, not a Live candidate")
            continue
        cfg = config(a)
        rule, why = route_rule(cfg)
        rec = (bindings.get("accounts") or {}).get(a["name"]) or {}
        if rule is None:
            parts.append(f"{a['name']}: not routable ({why})")
            continue
        h = manifest.digest(policy(cfg, now_markets, rule, dict(EXIT_RULES[rule]),
                                   rec.get("rules") if rules is None else rules(a)))[:16]
        if rec and (rec.get("status") != "active" or rec.get("policy_hash") != h):
            parts.append(f"{a['name']}: waiting for a binding to its current config")
            continue
        row = rows.get(rec.get("id"))
        current = {k: rec.get(k) for k in BOUND} if rec else None
        bad = row_problem(row, current, now_ms) if row is not None else None
        verdict = ("malformed report row" if bad else row["verdict"] if row
                   else "waiting for its first check" if rec else "not bound yet")
        gap = None if bad or not row else (row.get("failed") or row.get("gaps") or [None])[0]
        asof = row.get("asof_ms") if row and not bad else None
        cut = (f", evidence to {time.strftime('%d %b %H:%M UTC', time.gmtime(asof / 1000))}"
               if type(asof) is int else "")
        parts.append(f"{a['name']}: {verdict}" + (f" ({gap or bad}{cut})" if gap or bad else f" ({cut[2:]})" if cut else ""))
    return ("; ".join(parts) or "no normal Demo account") + f". {ROUTE}"
