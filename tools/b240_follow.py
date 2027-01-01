"""Rank eligible Demo accounts for Live, switch only while flat, and use the followed account’s decision and exit rules with Live execution safeguards."""
from __future__ import annotations

from fractions import Fraction
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as Late
from pathlib import Path
from types import SimpleNamespace

from engine.market import source_links

from config import EXIT_RULES
from log_io import append_jsonl, jsonl_records
from tools import b240_eligibility, b240_gates, demo_accounts, evidence, manifest, paper_experiments

RULE_KEYS = frozenset().union(*map(set, EXIT_RULES.values()))   # bot.VersionRisk drops these desk keys for a follow
NONE = "no Demo account qualifies or is proven: Live trades the owner's Start configuration"
NOT_PROVEN = "not proven on closed trades (the paper bar: 50 closed trades, 14 days, clearly above zero)"
BOARD_MS = 600_000          # Demo's scoreboard older than this is not current
LEAD_PCT = 2.0              # a followed account is replaced by one of its kind only when that one leads by this many points
LOG = "b240_follow.jsonl"   # in Live's log folder: every follow round and decision
MINUTE_MS = 60_000
CHECK_MS = 300_000          # the divergence monitor looks this often while an account is followed
TOLERANCE = 0.10            # more than this share of compared decisions differing is a divergence ...
MIN_COMPARED = 10           # ... once at least this many were compared
MATCH_MS = 120_000          # Live's position opened within this long after its decision minute is that decision's
MIN_PAIRS = 10              # closed trades paired with Demo's before Live's results can be judged worse ...
COST_MARGIN_BPS = 5.0       # ... and a pair counts as worse only beyond this margin per trade
TAIL_BYTES = 2_000_000      # the monitor reads at most this much of the end of each growing log
HOURS_PER_ROUND = 8         # 1H/15m refreshes per round at most, the most overdue first (60 markets: every ~8 minutes)
HOURS_MAX_MS = 1_200_000    # a market's 1H/15m older than this, not refreshed this round, sits the minute out
SPREAD_MAX = 0.005          # Maximum order-book spread for a followed entry.
FOLLOW_MAX = 10             # Maximum open positions while following an account.
CEILING = 0.30              # executor's hard ceiling: no position above 30% of equity (Live's existing rule)
DATA_CHECKS = ("SCOUT_ERROR", "DATA_MISSING", "INSTRUMENT_", "STALE_", "CLOCK_SKEW", "CROSSED_BOOK", "BAD_SIDE",
               "NOT_CRYPTO")   # the scan filter's data-integrity reasons (filter.py); its thresholds never judge a follow
MARGIN_PCT = 0.08 / 3       # paper_lab.MARGIN_PCT (a test keeps them equal): Demo's margin per position
MIN_SCORE = 0.30            # paper_lab.MIN_SCORE (a test keeps them equal): Demo's entry bar
QUIET = SimpleNamespace(log=lambda *a, **k: None)
BINANCE_BUDGET_S = 3.0      # Binance's crowd rows: at most this long in all per round (minute_volumes rule)...
BINANCE_QUIET_S = 30.0      # ... then, or after a 418/429, Binance rests this long
CROWD_ASK_MS = 300_000      # paper_lab.crowd_says asks again after this long (a test keeps them equal)


def _json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def never(*records):
    """True when the account, its binding or its frozen experiment record is marked never-Live, by the one shared
    predicate (paper_experiments.live_blocked: "research" or "demo_only" true, or "live_eligible" false, on the record
    or its definition); no field: an ordinary account."""
    return any(paper_experiments.live_blocked(r) for x in records if isinstance(x, dict)
               for r in (x, x.get("experiment") or {}))


MARKED = "marked Demo-only (demo_only, research or live_eligible false): never followed by Live"


def _runnable(a, rec, markets, desk):
    """Why Live cannot follow this normal Demo account now, or None: a never-Live marker, an exit Live cannot run as
    Demo does (route_rule, exit_parity against Live's caps), or no active binding of its current config."""
    if never(a, rec):
        return MARKED
    if not (_number(a.get("lev")) and a["lev"] > 0):
        return "no leverage in its config"
    cfg = demo_accounts.config(a)
    rule, no = demo_accounts.route_rule(cfg)
    no = no or demo_accounts.exit_parity(rule, desk)
    if no:
        return f"Live cannot run it as Demo does ({no})"
    h = manifest.digest(demo_accounts.policy(cfg, markets, rule, dict(EXIT_RULES[rule]), rec.get("rules")))[:16]
    if rec.get("status") != "active" or rec.get("policy_hash") != h or rec.get("exit") != rule:
        return "not bound to its current config"
    return None


def _accounts(root, desk_risk):
    """[(account, its binding record)] of Demo's normal accounts still trading, Demo's markets and Live's caps; None
    when the bindings cannot be read."""
    out = Path(root) / "logs" / "paper_lab"
    book, bindings = _json(out / "lab.json"), demo_accounts.load(out)
    if bindings is None:
        return None
    markets = [{k: m.get(k) for k in ("coin", "fut", "spot")} for m in book.get("markets") or []]
    desk = {k: v for k, v in (desk_risk or {}).items() if k not in RULE_KEYS}
    return ([(a, (bindings.get("accounts") or {}).get(a.get("name")) or {}) for a in book.get("accounts") or []
             if demo_accounts.normal(a) and not a.get("blown") and not a.get("retiring")], markets, desk)


def proven(root):
    """{account: its closed result after costs in % of its start} of the accounts that meet the paper bar."""
    from tools import paper_bar   # read only when Live chooses an account by itself
    return {x["name"]: round(x["net"] / x["account"]["money"] * 100, 4) for x in paper_bar.numbers(root)
            if x["ready"] and _number(x["account"].get("money")) and x["account"]["money"] > 0}


def candidates(root, now_ms, desk_risk):
    """([candidate], {account: why not}) of the normal accounts qualified now, best first. A candidate: {id, name,
    exit, net_return_pct, worst_loss_from_start_pct, luck, asof_ms}. desk_risk: Live's risk section."""
    root, now_ms = Path(root), int(now_ms)
    report = _json(root / b240_eligibility.REPORT)
    made = report.get("made_ms")
    if type(made) is not int or not 0 <= now_ms - made <= 2 * b240_eligibility.LOOK_S * 1000:
        return [], {"report": "B240's Live check is not current"}
    got = _accounts(root, desk_risk)
    if got is None:
        return [], {"bindings": "the account bindings cannot be read"}
    pairs, markets, desk = got
    rows, found, why, closed = report.get("versions") or {}, [], {}, proven(root)
    for a, rec in pairs:
        name = a.get("name")
        if no := _runnable(a, rec, markets, desk):
            why[name] = no
            continue
        current = {k: rec.get(k) for k in demo_accounts.BOUND}
        row = rows.get(rec.get("id"))
        bad = b240_eligibility.row_problem(row, current, now_ms) if row is not None else "no report row"
        if bad or row["verdict"] != "qualified":
            why[name] = bad or f"{row['verdict']}: {(row.get('failed') or row.get('gaps') or ['?'])[0]}"
            continue
        gates = _json(root / b240_gates.HOME / f"{rec['id']}.json")
        if any((gates.get(g) or {}).get("status") != "passed" or gates[g].get("binding") != current
               for g in ("b152", "forward")) or gates["forward"].get("against_live_mirror") != "not credibly worse":
            why[name] = "its luck-test receipts are not bound to its current binding"
            continue
        eq = row["equity"]
        if (e := a.get("earlier")) is not None:   # A re-admitted account qualifies on its whole Demo history
            exact = [b240_eligibility._number(x) for x in (e.get("net") or 0, eq.get("current_equity"), a.get("money"))]
            profit = (None if None in exact or not exact[2] > 0   # exact, as demo_live_shadow._equity's profit_pass
                      else (Fraction(exact[0]) + Fraction(exact[1]) - Fraction(exact[2])) / Fraction(exact[2]))
            ret = float(100 * profit) if profit is not None else float("nan")
            if profit is None or not profit > b240_eligibility.shadow.PROFIT:   # Apply the same account-wide limit across generations.
                why[name] = (f"qualified since its re-admission, but {ret:+.2f}% over its whole Demo history" if profit is not None
                             else "qualified since its re-admission, but its whole Demo history cannot be read exactly")
                continue
        if name not in closed:
            why[name] = NOT_PROVEN
            continue
        found.append({"id": rec["id"], "name": name, "exit": rec["exit"], "lev": a["lev"],
                      "net_return_pct": closed[name],
                      "worst_loss_from_start_pct": float(eq["worst_loss_from_start_pct"]),
                      "luck": gates["b152"].get("luck"), "asof_ms": row["asof_ms"]})
    return sorted(found, key=lambda c: (-c["net_return_pct"], c["id"])), why


def earners(root, now_ms, desk_risk):
    """Return runnable accounts ranked by their closed Demo results and the reasons other accounts were excluded."""
    root, now_ms = Path(root), int(now_ms)
    board = _json(root / "logs" / "paper_lab" / "board.json")
    last = board.get("last_ms")
    if not isinstance(last, (int, float)) or not 0 <= now_ms - last <= BOARD_MS:
        return [], {"board": "Demo's scoreboard is not current"}
    got = _accounts(root, desk_risk)
    if got is None:
        return [], {"bindings": "the account bindings cannot be read"}
    pairs, markets, desk = got
    found, why, closed = [], {}, proven(root)
    for a, rec in pairs:
        name = a.get("name")
        if no := _runnable(a, rec, markets, desk):
            why[name] = no
            continue
        if name not in closed:
            why[name] = NOT_PROVEN
            continue
        found.append({"id": rec["id"], "name": name, "exit": rec["exit"], "lev": a["lev"],
                      "return_pct": closed[name]})
    return sorted(found, key=lambda c: (-c["return_pct"], c["id"])), why


def _choice(prev, ranked, earners_):
    """(candidate, mode) to follow at a flat moment, or (None, None) when no account may be chosen: the best
    qualified (a qualified one always replaces a past earner); else the best past earner. One already followed stays
    unless another of its kind leads it by LEAD_PCT points (no flip-flop)."""
    for pool, mode, key in ((ranked, "qualified", "net_return_pct"), (earners_, "past earner", "return_pct")):
        if pool:
            cur = next((c for c in pool if c["id"] == prev.get("id")), None) \
                if (prev.get("mode") or "qualified") == mode else None
            return (cur if cur is not None and pool[0][key] - cur[key] < LEAD_PCT else pool[0]), mode
    return None, None


def notional(lev):
    """Demo's notional per position as a share of equity, under Live's hard ceiling (executor: 30%)."""
    return min(MARGIN_PCT * lev, CEILING)


def data_only(fres, snap=None):
    """The scan filter's verdict on a followed decision: only its data checks count (a stale or missing book, a bad
    side, not crypto, an instrument problem); its own cost, depth, spread and extension thresholds never judge it.
    The same book's ask and bid more than SPREAD_MAX of their mid apart skip
    it, logged as "spread above 0.5%"."""
    from dataclasses import replace
    bad = [r for r in fres.reasons or [] if str(r).startswith(DATA_CHECKS)]
    try:
        bid, ask = (float((snap or {}).get(k) or 0) for k in ("bid_px", "ask_px"))
    except (TypeError, ValueError):
        bid = ask = 0.0
    if 0 < bid <= ask and (ask - bid) / ((ask + bid) / 2) > SPREAD_MAX:
        bad.append(f"spread above 0.5%: {(ask - bid) / ((ask + bid) / 2) * 1e4:.0f} bps")
    return replace(fres, approved=not bad, reasons=bad)


def settings(lev):
    """The settings Live uses while following an account at this leverage."""
    return {"lev": lev, "margin_pct": round(MARGIN_PCT * 100, 4), "notional_pct": round(notional(lev) * 100, 4),
            "entry_bar": MIN_SCORE, "open_trades": f"one per coin, max {FOLLOW_MAX} open trades", "max_open": FOLLOW_MAX,
            "spread_max_pct": SPREAD_MAX * 100, "model_veto": "off while following"}   # Use the Demo sizing rule.


def _why(c, mode):
    if mode == "qualified":
        return (f"qualified: {c['net_return_pct']:+.2f}% net on closed trades, worst drop {c['worst_loss_from_start_pct']:.2f}%, luck test "
                "passed")
    return f"best past earner, not yet qualified: {c['return_pct']:+.2f}% on closed trades over its whole Demo history"


def step(prev, ranked, earners_, flat, now_ms):
    """(the follow state now, changed). prev: the last state or None. ranked: candidates(), earners_: earners(), best
    first. The state: {id, name, exit, mode, since_ms, entries, why}; id None = the user's Start configuration. It
    switches only while flat and only to an account of these lists; else it keeps what it follows, and new entries under
    it need it to be still what it was followed as (qualified, or a past earner)."""
    prev = prev if isinstance(prev, dict) and "id" in prev else {"id": None, "since_ms": None}
    pick, mode = _choice(prev, ranked, earners_)
    note = (f"; switches to {pick['name']} ({mode}) once Live is flat" if pick is not None
            and pick["id"] != prev.get("id") else "")
    if prev["id"] is None and (pick is None or not flat):
        st = {"id": None, "name": None, "exit": None, "mode": None, "entries": True, "why": NONE + ("" if flat else note)}
    elif flat and pick is not None:
        st = {"id": pick["id"], "name": pick["name"], "exit": pick["exit"], "mode": mode, "entries": True,
              "why": _why(pick, mode), "settings": settings(pick["lev"])}
    else:
        was = prev.get("mode") or "qualified"
        now = next((c for c in (ranked if was == "qualified" else earners_) if c["id"] == prev["id"]), None)
        st = {"id": prev["id"], "name": prev.get("name"), "exit": prev.get("exit"), "mode": was,
              "settings": prev.get("settings"), "entries": now is not None,
              "why": (_why(now, was) + note if now is not None else
                      f"no longer {'qualified' if was == 'qualified' else 'a past earner Live can run'}: no new entries "
                      f"under it; open positions keep their exits{note}")}
    st["since_ms"] = prev.get("since_ms") if st["id"] == prev["id"] and prev.get("since_ms") else int(now_ms)
    return st, st != prev


def said(st):
    """One plain line for the dashboard: which account Live follows (or none), since when and why, the divergence
    monitor's last look and the last divergence."""
    import time
    if not isinstance(st, dict) or "id" not in st:
        return "not recorded yet (Live has not run a round since B240 part 2)"
    when = lambda ms: time.strftime('%d %b %H:%M UTC', time.gmtime(ms / 1000))   # noqa: E731
    since = f" since {when(st['since_ms'])}" if type(st.get("since_ms")) is int else ""
    who = (f"follows {st.get('name')} ({st.get('mode') or 'qualified'}, exit {st.get('exit')})" if st["id"]
           else "follows no Demo account")
    out = f"{who}{since}: {st.get('why') or '?'}" + ("" if st.get("entries", True) else " (new entries paused)")
    k = st.get("settings") if st["id"] else None
    if isinstance(k, dict):
        out += (f"; Live uses its settings: {k.get('lev')}x, margin {k.get('margin_pct'):.2f}% and notional "
                f"{k.get('notional_pct'):.2f}% of equity per trade, entry bar {k.get('entry_bar')}, {k.get('open_trades')}"
                + (f", skip above {k['spread_max_pct']:g}% spread" if k.get("spread_max_pct") else "")
                + f", model veto: {k.get('model_veto') or 'off while following'}")
    elif st["id"] is None:
        out += "; Live uses its own Start settings"
    if st["id"] and st.get("monitor"):
        out += f"; divergence check: {st['monitor']}"
    d = st.get("diverged")
    if isinstance(d, dict) and type(d.get("at_ms")) is int:
        out += f"; stopped following {d.get('name')} {when(d['at_ms'])}: {d.get('why')}"
    return out


def _lines(path, tail=None):
    """The JSON rows of a log; tail: only its last `tail` bytes (a growing log is never read whole)."""
    try:
        with Path(path).open("rb") as fh:
            if tail is not None:
                fh.seek(max(0, fh.seek(0, 2) - tail))
                fh.readline() if fh.tell() else None   # a line cut in half is skipped
            return list(jsonl_records(fh, path))
    except OSError:
        return []


def _lab():
    from tools.live_shadow import _lab as lab   # tools.paper_lab, imported without changing Live's sys.path order
    return lab()


def reader(scanner):
    """Live's own candle reader (MarketScanner._candles: its stream, else one request through Live's OkxClient and the
    shared per-endpoint pacer, okx_client.public_get): OKX's rows, [] when it cannot read them. Every OKX read of a
    followed decision goes through it, never through paper_lab's own request path."""
    def read(inst, bar, limit):
        errors = []
        rows = scanner._candles(inst, bar, int(limit), errors, {"candles": 0})
        if errors and bar in ("1H", "15m", "1Dutc"):
            raise ValueError(errors[0])
        return rows

    return read


def _refresh(candles, lab, cache, markets, now):
    """The 1H/15m candles of the overdue markets (Demo asks every ten minutes), at most HOURS_PER_ROUND per round, the
    oldest first, read by Live's reader: never all markets in one burst before the round's entries."""
    due = sorted({m["coin"]: (cache["hours"].get(m["coin"], (0, None))[0], m["coin"], m) for m in markets
                  if now - cache["hours"].get(m["coin"], (0, None))[0] > 600_000}.values(), key=lambda d: d[:2])
    for _at, coin, m in due[:HOURS_PER_ROUND]:
        cache["hours"][coin] = (now, {bar: lab.closed_candles(candles(m["fut"], bar, 40)) for bar in ("1H", "15m")})


class _Limited(Exception):
    pass


class Crowd(dict):
    """Binance's crowd rows as paper_lab.crowd_says reads them (cache["binance"]: coin -> (asked at, row)), asked here
    and never inside the decision: a row older than Demo's five minutes is asked within BINANCE_BUDGET_S for the whole
    round (minute_volumes rule); after a timeout, 418 or 429 Binance rests BINANCE_QUIET_S. A row not in is
    unknown this minute (the account leaves that signal, as Demo does while Binance is busy) and is asked again later."""

    def __init__(self, get=source_links.get, clock=time.monotonic):
        super().__init__()
        self.http, self.clock, self.now, self.until, self.quiet, self.futs = get, clock, 0, 0.0, 0.0, {}

    def round(self, now_ms, markets):
        self.now, self.until = int(now_ms), self.clock() + BINANCE_BUDGET_S
        self.futs = {m["coin"]: m["fut"] for m in markets if m.get("coin") and m.get("fut")}

    def _get(self, url, **kw):
        r = self.http(url, **kw)
        if getattr(r, "status_code", 200) in (418, 429):
            raise _Limited(f"Binance answered {r.status_code}")
        return r

    def get(self, coin, default=None):
        seen = super().get(coin)
        if seen and self.now - seen[0] <= CROWD_ASK_MS:
            return seen
        left = self.until - self.clock()
        if coin not in self.futs or left <= 0 or self.clock() < self.quiet:
            return (self.now, None)
        import crowd   # the bot's Binance reader (paper_lab.binance_crowd is crowd.lookup)
        pool = ThreadPoolExecutor(1)
        try:
            row = pool.submit(crowd.lookup, self.futs[coin], self._get).result(timeout=left)
        except (Late, _Limited):
            self.quiet = self.clock() + BINANCE_QUIET_S
            return (self.now, None)
        except Exception:  # noqa: BLE001  this coin, this minute: unknown
            return (self.now, None)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)   # a hanging read ends on its own timeout, unread
        self[coin] = (self.now, row)
        return self[coin]


def opportunity_trace(instruments, strategy, cutoff, fingerprint, lines, summary):
    """Account for every fixed opportunity using the evaluator's saved outputs. No fills or market reads."""
    if type(cutoff) is not int or cutoff <= 0 or cutoff % MINUTE_MS or not fingerprint:
        raise ValueError("the trace needs a pinned configuration and a fixed decision-minute cutoff")
    rows = []
    counts = dict.fromkeys(("trade", "skip", "abstain", "missed", "invalid"), 0)
    same_minute = summary.get("decision_ms") == cutoff
    seen = set(summary.get("markets") or ())
    missed = summary.get("sat_out") or {}
    by_market = {}
    for line in lines:
        if line.get("strategy") == strategy:
            by_market.setdefault(line.get("inst_id"), []).append(line)
    for inst in dict.fromkeys(instruments):
        signals = by_market.get(inst, [])
        if not same_minute:
            stage, reason = "invalid", "The evaluation does not match the pinned cutoff"
        elif len(signals) > 1:
            stage, reason = "invalid", "More than one decision was emitted for this opportunity"
        elif signals:
            signal = signals[0]
            stage, reason = signal.get("action"), signal.get("why")
            if signal.get("decision_ms") != cutoff or stage not in ("trade", "skip"):
                stage, reason = "invalid", "The decision has a different cutoff or an unsupported action"
        elif inst in missed or "all" in missed:
            stage, reason = "missed", missed.get(inst) or missed["all"]
        elif inst in seen:
            stage, reason = "abstain", "The evaluator emitted no qualifying signal"
        else:
            stage, reason = "missed", "No evaluation was recorded for this opportunity"
        counts[stage] += 1
        rows.append({"opportunity_id": f"okx:{inst}:{cutoff}:{strategy}", "inst_id": inst, "strategy": strategy,
                     "decision_ms": cutoff, "fingerprint": fingerprint, "stage": stage, "reason": reason})
    return {"decision_ms": cutoff, "fingerprint": fingerprint, "counts": counts, "rows": rows}


def hourly_inputs(inst, cutoff, candles, cache, inputs, lab):
    """Use the exact closed minute and the most recent confirmed hour."""
    c1 = [b for b in lab.closed_candles(candles(inst, "1m", 100)) if b["ts"] + MINUTE_MS <= cutoff]
    if not c1 or c1[-1]["ts"] != cutoff - MINUTE_MS:
        return None, "no confirmed 1m candle at this cutoff"
    bars = {}
    for frame, venue, span, limit in lab.BAR_READS:
        key = (inst, frame)
        end = cutoff // span * span
        read_at, rows = cache.get(key, (0, []))
        wait = 50_000 if cutoff - end < lab.FAST_RETRY_MS else lab.FAST_RETRY_MS
        if (not rows or rows[-1]["ts"] + span < end) and cutoff - read_at >= wait:
            try:
                fetched = lab.closed_candles(candles(inst, venue, limit))
            except Exception:
                if frame != "1D":
                    raise
                fetched = []
            rows = [b for b in fetched if b["ts"] + span <= cutoff]
            cache[key] = (cutoff, rows)
        bars[frame] = [b for b in rows if b["ts"] + span <= cutoff]
    hours = bars["1H"]
    if not hours or hours[-1]["ts"] != cutoff // 3_600_000 * 3_600_000 - 3_600_000:
        return None, "the just-ended hour is not confirmed"
    extra = inputs.extra(inst, cutoff) if inputs is not None else {}
    return (c1, bars, extra), None


def hourly_decision(cfg, inst, cutoff, data, lab):
    """One exact manual opportunity. Reuse Demo's signal and absolute exit plan; never use its ATR fallback."""
    c1, bars, extra = data
    strategy = cfg["strategy"]
    signal = lab.read_signals(inst, c1, bars, cutoff, extra=extra)[strategy]
    if not lab.opposite_exit.signal_counts(signal["action"], bool(lab.exit_for(cfg, signal)), c1[-1]["ts"], cutoff):
        return None, signal.get("reason") or "no eligible B275 signal"
    side = "long" if signal["action"] == lab.LONG else "short"
    plan = lab.b275_strategies.plan(strategy, side, bars["1H"])
    if plan is None:
        return None, "the B277 plan requires confirmed ATR"
    # Exact-hourly resolution admits only the plain/explicit opposite configs. There is no separate model or filter.
    exact = {"policy_id": cfg["policy_id"], "implementation": cfg["hourly_version"],
             "strategy": strategy, "side": side, "cutoff_ms": cutoff,
             "stop": plan["stop"], "target": plan["tp"], "opposite": bool(cfg.get("opposite")),
             "deadline_ms": cutoff + lab.b275_strategies.MAX_HOLD_MINUTES * MINUTE_MS}
    line = {"event": "decision", "id": f"copy:{cfg['name']}", "signal_id": f"okx:{inst}:{cutoff}:{strategy}",
            "inst_id": inst, "decision_ms": cutoff, "ts_ms": cutoff, "side": side, "strategy": strategy,
            "action": "trade", "score": signal["score"], "raw_score": signal["score"], "why": signal.get("reason"),
            "exact_b277": exact}
    return line, None


def decide(root, st, snaps, now_ms, cache, candles, stream=None, inputs=None, specs=None, lab=None, minute=None,
           volumes=None, account=None):
    """([decision line], round line): the followed account's own decision on every Demo market Live scanned this
    minute, by Demo's code on Live's data. cache: kept by Live between rounds (its 1H/15m, crowd and BTC figures).
    candles: Live's reader (reader); every OKX read goes through it, and the crowd through Crowd's budget, so
    paper_lab never asks anything itself. stream: Live's market stream (BTC's ticker) or None. inputs: Live's model
    inputs (.extra), frozen for the round's minute by Live's cycle (LiveInputs.freeze). specs: {inst: Live's spec}.
    minute: the round's decision minute. volumes: Live's Binance minute volumes (LiveInputs.minute_volumes),
    which accel reads as Demo does; a round's snaps already carry them when Live trades accel itself.
    account: the config of the one Demo account the user put on Live (tools/live_copy), decided on Live's own
    scanned markets instead of a binding; ema5 also gets its closed 5m candles, as Demo's ema5_bars reads them."""
    lab = lab or _lab()
    cutoff = int(minute) if minute is not None else int(now_ms) // MINUTE_MS * MINUTE_MS
    done = {"event": "round", "id": st.get("id"), "decision_ms": cutoff, "ts_ms": int(now_ms), "markets": [],
            "sat_out": {}, "settings": st.get("settings")}
    if account is not None:
        doc = {"markets": [{"coin": i.split("-")[0], "fut": i} for i in snaps]}
        a = dict(account)
    else:
        doc = demo_accounts.read(Path(root) / "logs" / "paper_lab")
        rec = next((r for r in doc["accounts"].values() if r.get("id") == st.get("id") and r.get("status") == "active"),
                   None)
        if rec is None or not isinstance(rec.get("config"), dict):
            done["sat_out"] = {"all": "the followed binding is not active in Demo's book"}
            return [], done
        a = dict(rec["config"])
    book = {"markets": doc["markets"], "learn": {}}
    cache.setdefault("hours", {}), cache.setdefault("crowd", {})
    cache.update(inputs=inputs, fetch=True, b406_root=Path(root))
    if not isinstance(cache.get("binance"), Crowd):
        cache["binance"] = Crowd()
    cache["binance"].round(now_ms, doc["markets"])
    seen = cache.get("btc_days")
    if a.get("trend") and (not seen or now_ms - seen[0] > 3_600_000 or seen[0] // lab.DAY_MS != now_ms // lab.DAY_MS):
        got = lab.closed_candles(candles("BTC-USDC", "1Dutc", lab.TREND_DAYS + 5))   # paper_lab.btc_trend's own read
        cache["btc_days"] = (now_ms, got or (seen or (0, []))[1])
    btc = next((m for m in doc["markets"] if m.get("coin") == "BTC" and m.get("fut")), None)
    px = lab.Quotes()
    if btc:   # the brake reads BTC's ticker, as Demo
        got = stream.rows("tickers", [btc["fut"]]) if stream is not None else None
        row = (got or {}).get(btc["fut"]) or {"last": (snaps.get(btc["fut"]) or {}).get("mark_px")}
        px.add(btc["fut"], row)
    mine_m = [m for m in doc["markets"] if m.get("fut") in snaps]
    # Exact copies use hourly_inputs and hourly_decision. Keep the legacy follower's bounded reads.
    manual_rules = account is not None and a.get("strategy") not in lab.b275_strategies.NAMES
    if not manual_rules:
        try:
            _refresh(candles, lab, cache, ([btc] if btc else []) + mine_m, now_ms)
        except Exception:  # noqa: BLE001  what is not read sits out below
            pass

    def closed(inst, frame, limit):
        return lab.closed_candles(candles(inst, frame, limit))

    spans = {**lab.BAR_MS, "1D": lab.DAY_MS}
    vols = {i: s["binance_vol_1m"] for i, s in snaps.items() if isinstance(s, dict) and "binance_vol_1m" in s}
    if a.get("strategy") == "accel" and not vols and volumes is not None:
        vols = volumes([m["fut"] for m in mine_m]) or {}
    lines = []
    for m in doc["markets"]:
        if m.get("fut") not in snaps:
            continue
        try:
            c1 = [b for b in closed(m["fut"], "1m", 100) if b["ts"] + MINUTE_MS <= cutoff]
            if not c1 or c1[-1]["ts"] != cutoff - MINUTE_MS:
                done["sat_out"][m["fut"]] = "no closed 1m candle of this minute"
                continue
            hours = (lab.larger_bars(m, cutoff, cache, now_ms, read=closed) if manual_rules
                     else cache["hours"].get(m["coin"]))
            if not hours or now_ms - hours[0] > HOURS_MAX_MS:
                done["sat_out"][m["fut"]] = "its 1H/15m candles are not read yet"
                continue
            bars = {bar: [b for b in cs if b["ts"] + spans[bar] <= cutoff] for bar, cs in hours[1].items()}
            if a.get("strategy") == "ema5":   # paper_lab.ema5_bars' 300 closed 5m candles, read again per new bar
                five = cache.setdefault("5m", {}).get(m["coin"]) or []
                if not five or five[-1]["ts"] + lab.FIVE_MS < cutoff // lab.FIVE_MS * lab.FIVE_MS:
                    five = cache["5m"][m["coin"]] = lab.closed_candles(candles(m["fut"], "5m", 300))
                bars["5m"] = [b for b in five if b["ts"] + lab.FIVE_MS <= cutoff]
            mine = []
            vol = vols.get(m["fut"]) or {} if vols or volumes else None
            if a.get("b406_bundle"):
                extra = inputs.extra(m["fut"], cutoff) if inputs is not None else {}
                signals = lab._read(m["fut"], c1, bars, cutoff, vol, extra)
                if a["strategy"] in lab.b275_strategies.NAMES and cutoff % 3_600_000 >= MINUTE_MS:
                    continue
            else:
                signals = lab.read_signals(m["fut"], c1, bars, cutoff, vol)
            for strategy, sig in signals.items():
                if (strategy != a.get("strategy") or sig["action"] not in (lab.LONG, lab.SHORT) or "exit" not in sig
                        or not lab.exit_for(a, sig)):
                    continue
                _why, line, plan = lab.account_decision(QUIET, dict(a), strategy, sig, m, c1, book, px, now_ms, cache,
                                                        [None], None)
                exit_at = plan if isinstance(plan, dict) and plan.get("schema") == "b406-exit" else lab.exit_for(a, sig)
                spec = (specs or {}).get(m["fut"])
                mine.append({"event": "decision", "id": st["id"], "signal_id": f"okx:{m['fut']}:{cutoff}:{strategy}",
                             "inst_id": m["fut"], "decision_ms": cutoff, "ts_ms": int(now_ms),
                             "side": "long" if sig["action"] == lab.LONG else "short", "strategy": strategy,
                             "action": "skip" if line else "trade", "why": line, "score": sig.get("score"),
                             "raw_score": sig.get("raw_score"), "exit_at": exit_at,
                             # shortcut: linear contracts only (Live's USDT swaps); an inverse one has no result pairing
                             "ct_usd_per_px": spec.contract_value_usd(1.0)
                             if spec is not None and getattr(spec, "ct_type", "linear") != "inverse" else None})
            lines += mine
            done["markets"].append(m["fut"])
        except Exception as error:  # noqa: BLE001  as Demo: that market sits this minute out, with the reason
            done["sat_out"][m["fut"]] = f"{type(error).__name__}: {error}"[:200]
    return lines, done


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def rows(st, lines, now_ms):
    """Live's entry rows for the followed account's trades: Live's scan row shape, with the account's exit plan and its
    leverage and size (none without them: Live never guesses an account's settings)."""
    out, lev = [], (st.get("settings") or {}).get("lev")
    if not (_number(lev) and lev > 0):
        return out
    for x in lines:
        e, score = x.get("exit_at") or {}, x.get("score")
        if x.get("action") != "trade" or not isinstance(e, dict) or not all(_number(v) for v in (score, e.get("stop"), e.get("tp"), e.get("be"))) \
                or not e["stop"] > 0:
            continue
        out.append({"signal_id": x["signal_id"], "inst_id": x["inst_id"], "action": x["side"].upper(), "score": score,
                    "raw_score": x["raw_score"] if _number(x.get("raw_score")) else score, "strategy": x["strategy"],
                    "reason": f"follows Demo account {st['name']} (B240)", "candle_ts": x["decision_ms"] - MINUTE_MS,
                    "ts": int(now_ms), "follow": st["id"],
                    "components": {"follow": {"lev": lev, "notional_pct": notional(lev), "max_open": FOLLOW_MAX},
                                   "exit": {"version_id": f"account:{st['id']}", "name": st["exit"],
                                            "exit_rule": st["exit"], "stop_mode": "pct", "initial_stop_pct": e["stop"],
                                            "take_profit_pct": e["tp"], "breakeven_trigger_pct": e["be"],
                                            "trail_activation_pct": 1000.0}}})   # Demo never trails
    return out


def record(live_dir, lines, done):
    """Every follow decision, then the round, appended to Live's follow log (the monitor reads it)."""
    path = Path(live_dir) / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with append_jsonl(path, sync=True) as fh:
        fh.writelines(json.dumps(r, default=str) + "\n" for r in [*lines, done])   # a NaN stays readable


def _bps(net, notional):
    return net / notional * 1e4 if _number(net) and _number(notional) and notional > 0 else None


def monitor(root, live_dir, st, now_ms):
    """{"diverged", "why", "said"}: Live's decisions and results under the followed account against the Demo account's
    since Live began following it."""
    out, since, key = Path(root) / "logs" / "paper_lab", st.get("since_ms") or 0, st.get("id")
    mine = [r for r in _lines(Path(live_dir) / LOG, TAIL_BYTES) if r.get("id") == key
            and type(r.get("decision_ms")) is int and r["decision_ms"] >= since]
    rounds = {r["decision_ms"]: set(r.get("markets") or ()) for r in mine if r.get("event") == "round"}
    live = {(r.get("inst_id"), r["decision_ms"]): r for r in mine if r.get("event") == "decision"}
    trades = [t for t in _lines(out / "trades.jsonl", TAIL_BYTES) if t.get("account") == st.get("name")]
    held = next((a.get("positions") or [] for a in _json(out / "lab.json").get("accounts") or []
                 if a.get("name") == st.get("name")), [])
    entered = {(t.get("inst"), t["opened_ms"] // MINUTE_MS * MINUTE_MS): t for t in [*trades, *held]
               if type(t.get("opened_ms")) is int and t["opened_ms"] >= since}
    compared = differ = sat = 0
    for k in entered:   # Demo's own entries (round 7 keeps no decision rows): Live must have decided "trade" there
        if k[1] not in rounds or k[0] not in rounds[k[1]]:
            sat += k[1] in rounds   # Live decided that minute, not that market (sat out, or outside its scan)
            continue   # Live did not decide that minute (not running, or before it followed)
        compared += 1
        differ += (live.get(k) or {}).get("action") != "trade"   # a skip, or a Demo entry Live never decided (missed)
    closed = [r for r in _json(Path(live_dir) / "closed_trades.json").get("rows") or []
              if r.get("fully_closed") and _number(r.get("net")) and type(r.get("open_ms")) is int]
    pairs = []
    for (inst, minute), x in live.items():
        demo = entered.get((inst, minute))
        got = next((r for r in closed if r.get("inst_id") == inst and minute <= r["open_ms"] <= minute + MATCH_MS), None)
        if x.get("action") != "trade" or demo is None or got is None or not _number(x.get("ct_usd_per_px")):
            continue
        mine_bps = _bps(got["net"], (got.get("max_size") or got.get("size") or 0) * x["ct_usd_per_px"]
                        * (got.get("entry_px") or 0))
        demo_bps = _bps(demo.get("net_after_funding", demo.get("net")), demo.get("notional"))
        if mine_bps is not None and demo_bps is not None:
            pairs.append(mine_bps - demo_bps)
    bad = sum(d < -COST_MARGIN_BPS for d in pairs)   # worse beyond the cost margin; the rest count as not worse
    worse = b240_gates.sign_p(bad, len(pairs))
    rate = differ / compared if compared else 0.0
    said_ = (f"{compared - differ} of {compared} decisions agree with Demo (tolerance {TOLERANCE:.0%}, from "
             f"{MIN_COMPARED}); {sat} Demo entries on markets Live did not decide; {len(pairs)} closed trades paired, "
             f"Live worse by more than {COST_MARGIN_BPS:g} bps in {bad}" + (f" (p {worse:.3f})" if pairs else ""))
    why = (f"{differ} of {compared} decisions differ from Demo's (more than {TOLERANCE:.0%})"
           if compared >= MIN_COMPARED and rate > TOLERANCE else
           f"Live's results are credibly worse than Demo's on the same signals (p {worse:.3f} on {len(pairs)} trades)"
           if len(pairs) >= MIN_PAIRS and worse < evidence.Q else None)
    return {"diverged": why is not None, "why": why, "said": said_}


class Background:
    """The divergence monitor on its own thread, so its file reads never sit in Live's round; update() takes its newest
    result for the binding it was run for."""

    def __init__(self):
        import threading
        self.threading, self.thread, self.result = threading, None, None

    def start(self, *args):
        if self.thread is None or not self.thread.is_alive():
            self.thread = self.threading.Thread(target=self._run, args=args, name="b240-monitor", daemon=True)
            self.thread.start()

    def _run(self, *args):
        try:
            self.result = (args[2].get("id"), args[3], monitor(*args))
        except Exception:  # noqa: BLE001  no result: the next look tries again
            self.result = None

    def take(self, key):
        got, self.result = self.result, None
        return got[1:] if got and got[0] == key else None


def update(root, live_dir, prev, flat, now_ms, desk_risk, mon=None, *, confirm=None):
    """(the follow state, changed): first the divergence monitor of what Live follows (every CHECK_MS; a divergence
    blocks that binding for good; mon: a Background, so Live's round never waits for it), then the switch rule over
    the qualified accounts and past earners not blocked. flat:  -> bool, read only when a switch could happen. A
    qualified account whose own evidence is only stale (check not current) is kept, with no new entries, even
    at a flat moment: a stale report never causes a switch."""
    old = prev if isinstance(prev, dict) and "id" in prev else {"id": None, "since_ms": None}
    keep = {k: old[k] for k in ("blocked", "diverged", "checked_ms", "monitor") if k in old}
    blocked = list(keep.get("blocked") or [])
    got = mon.take(old["id"]) if mon is not None and old["id"] else None
    if old["id"] and old["id"] not in blocked and int(now_ms) - (keep.get("checked_ms") or 0) >= CHECK_MS:
        keep["checked_ms"] = int(now_ms)
        if mon is None:
            got = (int(now_ms), monitor(root, live_dir, old, now_ms))
        else:
            mon.start(root, live_dir, old, int(now_ms))
    if got and old["id"] not in blocked:
        keep["monitor"] = got[1]["said"]
        if got[1]["diverged"]:
            blocked = keep["blocked"] = (blocked + [old["id"]])[-50:]
            keep["diverged"] = {"id": old["id"], "name": old.get("name"), "why": got[1]["why"], "at_ms": got[0]}
    ranked, why = candidates(root, now_ms, desk_risk)
    ranked = [c for c in ranked if c["id"] not in blocked]
    earned = [c for c in earners(root, now_ms, desk_risk)[0] if c["id"] not in blocked]
    hold = (bool(old["id"]) and (old.get("mode") or "qualified") == "qualified" and old["id"] not in blocked
            and ("report" in why or "not current" in str(why.get(old.get("name")) or "")))
    if confirm is None:
        st, _changed = step(old, ranked, earned, False if hold else flat() if (ranked or earned or old["id"]) else True,
                            now_ms)
    else:
        st, _changed = step(old, ranked, earned, not hold, now_ms)
        switch = {**st, **{k: val for k, val in keep.items() if k not in ("checked_ms", "monitor")}}
        if st["id"] != old["id"] and not confirm(switch):
            st, _changed = step(old, ranked, earned, False, now_ms)
    if st["id"] != old["id"]:
        keep.pop("checked_ms", None), keep.pop("monitor", None)   # a new follow starts its own monitor
    st.update(keep)
    return st, st != prev
