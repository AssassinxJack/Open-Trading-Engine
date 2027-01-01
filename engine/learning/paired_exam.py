"""Offline, chronological account exam. The account clock and settled labels are independently pinned inputs."""
import hashlib
import json
import math
import re
from bisect import bisect_right
from collections import Counter
from copy import deepcopy
from pathlib import Path

from engine.learning import comparison_costs, evidence, fit_history, holdout, manifest, teaching

HOME = Path("logs/training/paired-exam")
POLICY = "paired-policy.json"
COVERAGE = ("scan_clock", "decision_inputs", "okx_quotes", "okx_costs", "okx_funding", "settled_labels")
SHA = re.compile(r"[a-f0-9]{64}")
PARITY_REASON = ("Demo parity is unverified. Demo retains the entry-time exit fee and can miss funding published after close.")


class Gap(RuntimeError):
    """The result cannot be established from the frozen evidence."""


def _gap_text(error, limit):
    """Keep the reason and the filename at the end of long OS errors."""
    message = str(error)
    if len(message) <= limit:
        return message
    head = limit // 2
    tail = limit - head - 3
    return f"{message[:head]}...{message[-tail:]}"


def spans(window):
    return {month: [holdout._ms(month), holdout._ms(holdout._month(holdout._index(month) + 1))]
            for month in fit_history.months(*window)}


def required(window):
    months = list(spans(window).values())
    return len(months) == 12 and [months[0][0], months[-1][1]] == list(window)


def location(root, window):
    return root / HOME / f"{holdout._day(window[0])[:7]}_{holdout._day(window[1] - 1)[:7]}"


def pin(root, window):
    try:
        return {"sha256": manifest.sha256(location(root, window) / "manifest.json")}
    except OSError as error:
        return {"reason": f"Offline paired evidence manifest unavailable ({type(error).__name__})."}


def scope(recipe, recipes, actions, cap, universes):
    return manifest.digest([recipe, recipes, actions, cap, universes])


def number(value, name):
    return evidence._finite(value, name)


def stamp(value, name):
    return evidence._ms(value, name)


def frames(path, expected, check):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for i, raw in enumerate(stream):
            if i % 2048 == 0:
                check()
            digest.update(raw)
            yield json.loads(raw)
    if digest.hexdigest() != expected:
        raise Gap("quote and decision tape differs from its pin")


def costs(frame, inst, side, notional):
    try:
        slip, stop, entry_fee, exit_fee, capacity = (number(v, f"{inst} {side} costs")
                                                    for v in frame["costs"][inst][side])
    except (KeyError, TypeError, ValueError):
        raise Gap(f"{inst} {side} has no dated execution and fee evidence") from None
    if min(slip, stop, entry_fee, exit_fee) < 0 or max(slip, stop) >= 10_000 or max(entry_fee, exit_fee) >= 1 or not 0 < notional <= capacity:
        raise Gap(f"{inst} {side} costs do not cover the traded size")
    return slip, stop, entry_fee, exit_fee


def quote_frame(frame, now, paper):
    px = paper.Quotes()
    for inst, row in frame["quotes"].items():
        seen, last, bid, ask = row
        px.add(inst, {"last": number(last, inst), "bidPx": number(bid, inst),
                      "askPx": number(ask, inst), "ts": stamp(seen, inst)})
        if paper.executable_quote(px, inst, now) is None:
            raise Gap(f"{inst} has no fresh executable quote at {now}")
    return px


class Account:
    def __init__(self, name, policy, start, *, comparison=None):
        from engine.demo import paper_lab as paper

        self.paper = paper
        self.comparison = comparison
        self.book = dict(paper.empty_account(), name=name, strategy="round_selector", market="fut", lev=paper.ROUND_LEVERAGE)
        self.policy = policy
        self.peak = self.month_peak = self.equity = self.book["money"]
        self.worst = self.month_worst = self.fees = self.funding = 0.0
        self.entries, self.closes, self.posts, self.weeks = [], [], [], []
        self.pending = 0
        self.last = start

    def snapshot(self):
        book, positions = self.book, self.book["positions"]
        # Demo defers open-position fees and funding in its realized counter.
        cash = book["money"] + book["realized"] + math.fsum(
            self.paper.position_funding(p, self.last) - p["notional"] * p["fee_in"] for p in positions)
        return {"as_of_ms": self.last, "cash_usd": cash, "equity_usd": self.equity,
                "drawdown_usd": self.worst, "month_drawdown_usd": self.month_worst,
                "posted_fees_usd": self.fees, "posted_funding_usd": self.funding,
                "funding_pending": self.pending, "trades": book["trades"], "retired": bool(book.get("retiring")),
                "positions": deepcopy(positions)}

    def mark(self, px, now):
        eq = self.paper.equity(self.book, px, now)
        if eq is None or not math.isfinite(eq):
            raise Gap("missing liquidation mark")
        self.last, self.equity = now, eq
        self.peak, self.month_peak = max(self.peak, eq), max(self.month_peak, eq)
        self.worst = max(self.worst, self.peak - eq)
        self.month_worst = max(self.month_worst, self.month_peak - eq)

    def closed(self, trade, px=None):
        notional = trade["qty"] * trade["exit"]
        row = {name: trade[name] for name in (
            "ref", "inst", "side", "qty", "entry", "exit", "fee_in", "fee_out", "gross", "fees", "funding",
            "net", "why", "opened_ms", "closed_ms", "trigger_ms", "processed_ms", "exit_source")}
        if self.comparison is not None:
            inst, side = trade["inst"], trade["side"]
            row["taker_fee_usd"] = notional * trade["fee_out"]
            if trade["why"] in ("stop", "stop at entry", "milk stop"):
                row["stop_extra_bps"] = self.comparison.execution(inst, side, "stop", notional)
                row["stop_quote"] = px[inst][0]
        self.fees += notional * trade["fee_out"]
        self.closes.append(row)

    def funding_post(self, position, charged, now, revision, mark, rate, cash_per_coin, previous):
        sign_qty = -self.paper._sign(position) * position["qty"]
        total = sign_qty * cash_per_coin
        amount = total - sign_qty * previous
        if not math.isfinite(total) or not math.isfinite(amount):
            raise Gap(f"{position['inst']} non-finite funding cash at {charged}")
        if any(p is position for p in self.book["positions"]):
            position.setdefault("funding_events", {})[str(charged)] = total
        else:
            self.book["realized"] += amount
        self.funding += amount
        if revision == 0:
            self.pending -= 1
        self.posts.append({"ref": position["ref"], "inst": position["inst"], "charge_ms": charged,
                           "published_ms": now, "revision": revision, "charge_mark": mark, "rate": rate,
                           "amount_usd": amount})

    def quote(self, px, now, frame):
        from engine.decisions.compass_live import check_held_cross

        paper, book = self.paper, self.book
        stops = {}
        for p in book["positions"]:
            inst = p["inst"]
            if inst not in px or paper._gap_start(p, now) is not None:
                raise Gap(f"{inst} held quote clock has a gap at {now}")
            if self.comparison is None:
                _, stops[inst], _, p["fee_out"] = costs(frame, inst, p["side"], p["qty"] * max(p["entry"], px[inst][2]))
            else:
                stops[inst] = self.comparison.execution(inst, p["side"], "stop")
        for trade in paper.manage(book, px, now, stop_cost=lambda p: stops[p["inst"]]):
            self.closed(trade, px)
        for p in list(book["positions"]):
            strategy, inst = p["strategy"], p["inst"]
            if strategy not in ("ema", "ema5"):
                continue
            step = paper.MINUTE_MS * (1 if strategy == "ema" else 5)
            cutoff = now // step * step
            cursor = p.get("round_cross_check", {})
            checked = cursor.get("checked_ms", p["opened_ms"])
            if cutoff > checked and not cursor.get("trigger_ms"):
                bars = frame.get("ema", {}).get(inst, {}).get(strategy, ())
                through, trigger = check_held_cross(p, strategy, bars, cutoff, now, versioned=True, checked=checked)
                if trigger is None and through != cutoff:
                    raise Gap(f"{inst} {strategy} held cross evidence is missing at {cutoff}")
                p["round_cross_check"] = {"checked_ms": through, "trigger_ms": trigger, "observed_ms": now}
            if trade := paper.fill_round_cross(book, p, px, now):
                self.closed(trade)
        self.mark(px, now)
        if not book.get("retiring") and paper.loss_limit(book, px, now):
            book["retiring"] = True
            for p in list(book["positions"]):
                fill = px[p["inst"]][1 if p["side"] == "long" else 2]
                self.closed(paper.close(book, p, fill, paper.experiments.LOSS_REASON, now))
            self.mark(px, now)

    def offer(self, offer, px, now, frame, recipes, cap):
        from engine.learning import compass_exam, exit_evidence
        from engine.learning.strategy_registry import NATIVE_EXITS, native as is_native

        paper, book = self.paper, self.book
        inst, cutoff = offer["inst"], stamp(offer["cutoff_ms"], "decision minute")
        opportunity = deepcopy(offer["opportunity"])
        if (cutoff % paper.MINUTE_MS or not cutoff <= now < cutoff + paper.MINUTE_MS or inst not in px
                or opportunity["opportunity_id"] != f"okx:{inst}:{cutoff}" or opportunity["decision_ms"] != now
                or opportunity["signals"] is None):
            raise Gap(f"{inst} incomplete decision at {now}")
        if stamp(opportunity["market"]["available_ms"], "market availability") > now:
            raise Gap(f"{inst} future market inputs")
        orders = {(row["strategy"], row["settings_id"]): row["order"] for row in offer["orders"]}
        market = {"fut": inst, "coin": inst.split("-", 1)[0]}
        for signal in opportunity["signals"]:
            key = signal["strategy"], signal["settings_id"]
            order = orders[key]
            if (stamp(signal["available_ms"], "signal availability") > now or order["action"] not in (paper.LONG, paper.SHORT)
                    or signal["inputs"]["side"] != (1 if order["action"] == paper.LONG else -1)
                    or type(signal["eligible"]) is not bool or signal.get("exit_cohort") is not None
                    or any(number(value, "decision cost") < 0 for value in signal["cost_bps"].values())):
                raise Gap(f"{inst} cannot verify the decision inputs at {now}")
            signal["eligible"] = (signal["eligible"] and paper.eligible(book, market, order, px, now)
                                  and len(book["positions"]) < cap)

        def history(recipe):
            rows = offer["exit_history"]
            for bar, series in rows.items():
                if bar in ("swing_start_ms", "listed_ms"):
                    continue
                step = paper.BAR_MS.get(bar) or paper.FAR_BARS[bar]
                if any(stamp(b["ts"], "exit bar") + step > cutoff
                       or stamp(b["available_ms"], "exit bar availability") > now for b in series):
                    raise Gap(f"{inst} future exit history")
            return rows

        targets = []
        if not isinstance(self.policy, list):
            targets = paper.round_target_signals(self.policy, opportunity, orders, recipes, px[inst], cutoff, history)
        decision = next(compass_exam.decisions(self.policy, [opportunity]))
        if decision["skip_reason"] == "missing data":
            raise Gap(f"{inst} model decision inputs are incomplete at {now}")
        if not decision["selected"]:
            return
        choice = decision["selected"]
        strategy, settings, variant = (choice[k] for k in ("strategy", "settings_id", "exit_variant"))
        recipe, order = recipes[variant], orders[strategy, settings]
        side = "long" if order["action"] == paper.LONG else "short"
        notional = (book["money"] + book["realized"]) * paper.MARGIN_PCT * book["lev"]
        if self.comparison is None:
            slip, _, fee_in, fee_out = costs(frame, inst, side, notional)
        else:
            slip = self.comparison.execution(inst, side, "market_entry", notional)
            fee_in = fee_out = self.comparison.fee(inst)
        native = is_native(variant)
        if (native != (strategy in NATIVE_EXITS) or native != bool(order.get("b277_plan"))
                or native != is_native(recipe.get("exit_rule") or "")):
            raise Gap(f"{inst} inconsistent exit plan")
        if native and recipe["max_hold_minutes"] != paper.b275_strategies.MAX_HOLD_MINUTES:
            raise Gap(f"{inst} inconsistent native deadline")
        plan = None if native else lambda direction, fill: paper.experiments.exit_plan(
            direction, fill, cutoff, recipe, history(recipe), paper.atr)
        if variant == exit_evidence.ALTERNATE and targets:
            plan = lambda direction, fill: paper.round_target_plan(direction, fill, cutoff, recipes, history(recipe))
        ref = f'{book["name"]}:{cutoff}:{inst}'
        try:
            position = paper.open_position(book, market, strategy, {**order, "exit": None} if native else order,
                                           None, px, now, ref=ref, plan=plan, execution=(slip, fee_in, fee_out))
        except paper.TargetCohortUnavailable:
            if variant != exit_evidence.ALTERNATE or not targets:
                raise
            # Recompute the decision without the alternate, as the Demo scanner does.
            for signal in targets:
                signal.pop("exit_cohort", None)
            fallback = {**offer, "opportunity": opportunity}
            return self.offer(fallback, px, now, frame, {k: v for k, v in recipes.items() if k != exit_evidence.ALTERNATE}, cap)
        position.update(exit_variant=variant, decision_ms=now, bar_cutoff_ms=cutoff, round_settings_id=settings,
                        round_model_version=decision.get("model_version"))
        entry = {name: position[name] for name in (
            "ref", "inst", "side", "qty", "notional", "entry", "fee_in", "fee_out", "opened_ms", "decision_ms",
            "bar_cutoff_ms", "strategy", "round_settings_id", "exit_variant", "round_model_version", "stop", "tp", "deadline")}
        paid = position["notional"] * fee_in
        if self.comparison is not None:
            entry.update(taker_fee_usd=paid, entry_floor_bps=slip, entry_last=px[inst][0],
                         entry_touch=px[inst][2 if side == "long" else 1])
        self.entries.append(entry)
        self.fees += paid
        self.mark(px, now)


def pinned_json(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise Gap(f"{path.name} differs from its evidence pin")
    return json.loads(raw)


class Funding:
    def __init__(self, history, span, expected_scope):
        if history["scope"] != expected_scope or history["window"] != span or not history["instruments"]:
            raise Gap("pre-exam funding coverage has a different scope or window")
        self.charges = {inst: [] for inst in history["instruments"]}
        self.covered_instruments = frozenset(self.charges)
        self.publications, self.holders = {}, {}
        start, stop = span
        for inst, rows in history["instruments"].items():
            for charged in rows["charges"]:
                self.charge(inst, charged, start - 1, stop - 1)
            for observed, charged, revision, mark, rate in rows["posts"]:
                if stamp(observed, "funding observation") >= stop:
                    raise Gap(f"{inst} pre-exam publication is outside its coverage")
                self.publish(inst, charged, revision, mark, rate, observed)

    def charge(self, inst, charged, last, now):
        times = self.charges.setdefault(inst, [])
        if not last < stamp(charged, "funding charge") <= now or (times and charged <= times[-1]):
            raise Gap(f"{inst} duplicate or out-of-time funding charge at {charged}")
        times.append(charged)
        self.publications[inst, charged] = []

    def publish(self, inst, charged, revision, mark, rate, now):
        key = inst, stamp(charged, "funding charge")
        revision = stamp(revision, "funding revision")
        rate = number(rate, "funding rate")
        if mark is not None or rate:
            mark = number(mark, "funding charge mark")
            if mark <= 0:
                raise Gap(f"{inst} invalid funding mark at {charged}")
        versions = self.publications.get(key)
        if versions is None or now < charged:
            raise Gap(f"{inst} funding publication without one valid charge at {charged}")
        if revision < len(versions) and versions[revision][1:3] == (mark, rate):
            return
        if revision != len(versions) or (versions and now <= versions[-1][0]):
            raise Gap(f"{inst} conflicting funding publication or missing revision at {charged}")
        cash_per_coin = (mark or 0.0) * rate
        if not math.isfinite(cash_per_coin):
            raise Gap(f"{inst} non-finite funding amount at {charged}")
        previous = versions[-1][3] if versions else 0.0
        versions.append((now, mark, rate, cash_per_coin))
        for account, position in self.holders.get(key, ()):
            account.funding_post(position, charged, now, revision, mark, rate, cash_per_coin, previous)

    def advance(self, frame, books, last, now):
        for inst, charged in frame.get("charges", ()):
            self.charge(inst, charged, last, now)
            held = [(account, p) for account in books.values() for p in account.book["positions"]
                    if p["inst"] == inst and p["opened_ms"] < charged]
            if held:
                self.holders[inst, charged] = held
                for account, _ in held:
                    account.pending += 1
        for inst, charged, revision, mark, rate in frame.get("posts", ()):
            self.publish(inst, charged, revision, mark, rate, now)

    def label_costs(self, inst, opened, closed, expected, cutoff):
        if inst not in self.covered_instruments:
            raise Gap(f"{inst} has no independent funding coverage")
        times = self.charges[inst]
        charges = times[bisect_right(times, opened):bisect_right(times, closed)]
        if [stamp(x, "applicable funding charge") for x in expected] != charges:
            raise Gap(f"{inst} close and ledger disagree on applicable funding at {closed}")
        published, amounts = 0, []
        for charged in charges:
            versions = self.publications[inst, charged]
            latest = bisect_right(versions, cutoff - 1, key=lambda version: version[0]) - 1
            if latest < 0:
                return None
            seen, _, _, cash_per_coin = versions[latest]
            published = max(published, seen)
            amounts.append(cash_per_coin)
        return published, math.fsum(amounts)


def dated_fill_values(name, closed, entry, exit_, fee_in, fee_out):
    entry, exit_, fee_in, fee_out = (number(v, "dated close value") for v in (entry, exit_, fee_in, fee_out))
    if min(entry, exit_) <= 0 or min(fee_in, fee_out) < 0 or max(fee_in, fee_out) >= 1:
        raise Gap(f"{name} has invalid dated fill and fee evidence at {closed}")
    return entry, exit_, fee_in, fee_out


def settled_net_bps(side, entry, exit_, fee_in, fee_out, funding_per_coin):
    result = side * (exit_ - entry - funding_per_coin) - entry * fee_in - exit_ * fee_out
    return number(result / entry * 10_000, "exact net label")


def witnessed_part(home, name, sha, part, cutoffs, ledger, actions, withheld):
    """Verify the pinned closes once and build the label views without posting funding."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES

    proof = pinned_json(home / name.replace(".bin", ".closes.json"), sha)
    inst, rows = proof["inst"], proof["rows"]
    size = len(part["ms"])
    if inst != f"{part['coin'].item()}-USDT-SWAP" or len(rows) != size:
        raise Gap(f"{name} close evidence does not cover its label rows")
    if any(part[k].shape != (size,) or part[k].dtype.kind not in "iu" for k in ("ms", "end", "action")):
        raise Gap(f"{name} has malformed label identities or times")
    codes = [tuple(action) for action in part["actions"].tolist()]
    outer = max(cutoffs)
    prior = part["ms"] < outer
    # Future decisions have no action code in this refit.
    action_column = np.where(prior, part["action"], len(codes))
    views = [{**part, "action": action_column, "known": np.full(size, np.iinfo(np.int64).max, dtype=np.int64),
              "settled_net_bps": np.zeros(size, dtype=np.float64)} for _ in cutoffs]
    side_column = FEATURES.index("side")
    seen = set()
    for i in np.flatnonzero(prior):
        decision, end, action = (int(part[k][i]) for k in ("ms", "end", "action"))
        if not 0 <= action < len(codes) or codes[action] not in actions or (decision, codes[action]) in seen:
            raise Gap(f"{name} has an unknown or duplicate settled action at {decision}")
        seen.add((decision, codes[action]))
        if rows[i] is None:
            raise Gap(f"{name} has no independent close evidence at {decision}")
        ms, strategy, settings, variant, side, opened, closed, observed, entry, exit_, fee_in, fee_out, charges = rows[i]
        side = number(side, "close side")
        if (stamp(ms, "close decision") != decision or (strategy, settings, variant) != codes[action]
                or side not in (-1, 1) or side != part["x"][i, side_column]
                or not decision <= stamp(opened, "open fill") <= stamp(closed, "close fill") == end
                or closed > stamp(observed, "close availability")):
            raise Gap(f"{name} close evidence conflicts with its label at {decision}")
        if observed >= outer:
            withheld["close"] += 1
            continue
        settled = ledger.label_costs(inst, opened, closed, charges, outer)
        if settled is None:
            withheld["funding"] += 1
            continue
        entry, exit_, fee_in, fee_out = dated_fill_values(name, closed, entry, exit_, fee_in, fee_out)
        for cutoff, view in zip(cutoffs, views):
            if observed >= cutoff:
                continue
            # The outer amounts are reusable only when every selected version was already public.
            costs = settled if settled[0] < cutoff else ledger.label_costs(inst, opened, closed, charges, cutoff)
            if costs is None:
                continue
            published, funding_per_coin = costs
            view["known"][i] = max(observed, published)
            view["settled_net_bps"][i] = settled_net_bps(side, entry, exit_, fee_in, fee_out, funding_per_coin)
    return views


def covered(home, month, span, expected_scope, tape, *, allow_gaps=False, comparison_sha=None):
    path = home / f"{month}.coverage.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != tape["coverage_sha256"]:
        raise Gap("monthly source coverage receipt differs from its pin")
    doc = json.loads(raw)
    if doc["scope"] != expected_scope or doc["window"] != span or doc["tape"] != tape["sha256"]:
        raise Gap("monthly source coverage has a different scope, window or tape")
    missing = [name for name in COVERAGE if not SHA.fullmatch(str(doc["sources"].get(name, "")))]
    if missing:
        raise Gap(f"{month} monthly source coverage is incomplete: {missing}")
    if comparison_sha is not None and doc["sources"]["okx_costs"] != comparison_sha:
        raise Gap(f"{month} cost coverage differs from the frozen comparison snapshot")
    gaps = doc.get("gaps", {})
    if gaps and (not allow_gaps or not isinstance(gaps, dict)
                 or any(not isinstance(why, str) or not why for why in gaps.values())):
        raise Gap(f"{month} monthly source coverage is incomplete: {gaps}")
    if gaps:
        return None, gaps
    counts = doc["counts"]
    if set(counts) != {"frames", "offers", "charges", "posts"} or any(stamp(v, k) != v for k, v in counts.items()):
        raise Gap("monthly coverage has no valid event counts")
    return (counts, gaps) if allow_gaps else counts


def settled_manifest(info, seed_cutoff, window):
    settled = info["settled"]
    if (not settled["parts"] or settled["parts"].keys() != settled["closes"].keys()
            or not SHA.fullmatch(settled["funding_sha256"])
            or not 0 < stamp(settled["start_ms"], "history start") < min(seed_cutoff, window[0])
            or any(not re.fullmatch(r"settled-[a-zA-Z0-9_-]+\.bin", name) or not SHA.fullmatch(sha)
                   or not SHA.fullmatch(settled["closes"][name]) for name, sha in settled["parts"].items())):
        raise Gap("the settled history has no usable part, close or funding pins")
    return settled


def admit_offer(offer, admitted, now, actions):
    """Month membership gates entries only. Carry uses its existing quotes, costs and funding."""
    inst = offer["inst"]
    if inst not in admitted or now >= admitted[inst]:
        raise Gap(f"{inst} is outside the opening entry cohort at {now}")
    signals = [(signal["strategy"], signal["settings_id"]) for signal in offer["opportunity"]["signals"]]
    orders = [(order["strategy"], order["settings_id"]) for order in offer["orders"]]
    absent = [tuple(identity) for identity in offer["no_signal"]]
    claims = signals + absent
    if len(claims) != len(actions) or set(claims) != actions or len(orders) != len(signals) or set(orders) != set(signals):
        raise Gap(f"{inst} offer does not cover the frozen action roster at {now}")


def selection(books, looks, benchmark):
    tests, candidate = {}, None
    for name, other in (("A", "B"), ("B", "A")):
        account = books[name]
        for against in (benchmark, other):
            theirs = books[against]
            weekly = [(end - start) - (b_end - b_start) for start, end, b_start, b_end in
                      zip(account.weeks, account.weeks[1:], theirs.weeks, theirs.weeks[1:])]
            informative = sum(abs(v) > 1e-8 for v in weekly)
            stats = evidence.mbb(weekly)
            adjusted = min(1.0, stats["p"] * (4 * (1 + looks["rounds"])))
            tests[f"{name}/{against}"] = {**stats, "informative_weeks": informative, "adjusted_p": adjusted,
                                         "passes": informative >= evidence.WEEKS and stats["low"] > 0 and adjusted < evidence.Q}
        if (looks["fresh"] and not looks["seen"] and account.equity > account.book["money"]
                and tests[f"{name}/{benchmark}"]["passes"] and tests[f"{name}/{other}"]["passes"]):
            candidate = name
    return {"winner": None, "candidate": candidate, "benchmark": benchmark,
            "comparisons": tests, "earlier_looks": looks["rounds"]}


def sit(root, window, pin, fixed, best, looks, recipes, cap, expected_scope, check, *,
        incumbent_named=False, membership=None, roster=None):
    """Read only pinned local rows. An unproved month leaves subsequent balance and selection unknown."""
    from engine.decisions import strategy_selector

    months, home = spans(window), location(root, window)
    simulation = comparison_costs.PIN in pin
    incumbent = best.get("policy")
    benchmark = "best" if incumbent_named or incumbent and incumbent["cutoff_ms"] < window[0] else "reference"
    report = {"window": list(window), "source": pin, "seed": fixed["model_version"], "status": "incomplete",
              "months": {month: {"window": span, "status": "unavailable"} for month, span in months.items()},
              "gaps": {}, "final": None, "selection": {"benchmark": benchmark, "winner": None},
              "demo_parity": {"status": "unverified", "reason": PARITY_REASON}}
    if simulation:
        report.update(mode=comparison_costs.MODE, promotion_eligible=False,
                      selection={"benchmark": None, "winner": None, "candidate": None},
                      demo_parity={"status": "unverified", "reason": comparison_costs.NOTICE})
    if not simulation and incumbent_named and (not incumbent or incumbent["cutoff_ms"] >= window[0]):
        report["gaps"]["incumbent"] = best.get("why", "The as-of incumbent is unavailable or learned from the exam window.")
        return report, None
    if "sha256" not in pin:
        report["gaps"]["inputs"] = pin["reason"]
        return report, None
    try:
        raw = (home / "manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
            raise Gap("offline evidence manifest changed after the round froze")
        info = json.loads(raw)
        if (info["schema"] != (3 if membership is not None else 2) or info["venue"] != "OKX" or info["window"] != list(window)
                or info["scope"] != expected_scope or info["fit_recipe"] != fit_history.RECIPE
                or not isinstance(info["months"], dict) or set(info["months"]) - months.keys()):
            raise Gap("offline evidence differs from the frozen window, recipe, roster or rules")
        comparison_sha = pin.get(comparison_costs.PIN)
        if (simulation != (comparison_costs.PIN in info)
                or simulation and (membership is None or not comparison_sha or info[comparison_costs.PIN] != comparison_sha)):
            raise Gap("Missing or mismatched frozen comparison cost snapshot pin")
        comparison = comparison_costs.load(home, comparison_sha) if simulation else None
        if comparison is not None:
            report["comparison_costs"] = {"sha256": comparison_sha, "as_of_ms": comparison.as_of_ms,
                                          "gaps": comparison.gaps}
        settled = settled_manifest(info, fixed["cutoff_ms"], window)
        earliest = settled["first_decision_ms"] if membership is not None else dict.fromkeys(settled["parts"], 0)
        roster_ids = {(spec["strategy"], spec["settings_id"]) for spec in (roster or fixed["actions"])}
        ledger = Funding(pinned_json(home / "funding-history.json", settled["funding_sha256"]),
                         [settled["start_ms"], window[0]], expected_scope)
        actions = {(a["strategy"], a["settings_id"], exit_) for a in fixed["actions"] for exit_ in a["allowed_exits"]}
        report["settled_parts"] = settled["parts"]
        report["settled_closes"] = settled["closes"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, ArithmeticError, Gap) as error:
        report["gaps"]["inputs"] = str(error)[:250]
        return report, None

    runtime = strategy_selector.load_round(fixed)
    books = {name: Account(name, runtime, window[0], comparison=comparison) for name in ("A", "B")}
    if comparison is None:
        books[benchmark] = Account(benchmark, best["runtime"] if benchmark == "best" else fixed["actions"], window[0])
    report["start"] = {name: account.snapshot() for name, account in books.items()}

    counts = {}
    for month, span in months.items():
        try:
            if month in pin.get("gaps", {}):
                raise Gap(str(pin["gaps"][month]))
            tape = info["months"][month]
            if not all(SHA.fullmatch(tape[name]) for name in ("sha256", "coverage_sha256")):
                raise Gap("missing monthly input pins")
            counts[month] = covered(home, month, span, expected_scope, tape, comparison_sha=comparison_sha)
            if comparison is not None:
                uncovered = sorted(membership[month].keys() - comparison.rows.keys())
                if uncovered:
                    report["gaps"][month] = {inst: comparison.gaps.get(inst, "no verified per-swap row") for inst in uncovered}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, Gap) as error:
            report["gaps"][month] = f"{month}: {_gap_text(error, 225)}"
    for account in books.values():
        account.weeks.append(account.equity)
    fitted = fixed
    report["lessons_enabled"] = True
    week = window[0] + evidence.WEEK_MS
    for month, (start, stop) in months.items():
        check()
        if month in report["gaps"]:
            break
        month_report = report["months"][month]
        for account in books.values():
            account.month_peak, account.month_worst = account.equity, 0.0
        try:
            if start != window[0]:
                eligible_parts = {name: sha for name, sha in settled["parts"].items() if earliest[name] < start}
                for name in sorted(eligible_parts.keys() & pin.get("part_gaps", {}).keys()):
                    raise Gap(f"{name}: {pin['part_gaps'][name]}")
                history = fit_history.opened({"parts": eligible_parts, "span": [settled["start_ms"], start], "settled": True},
                                             home, None, fixed["actions"], start, fit_history.filters_in(fixed))
                withheld, met = {"close": 0, "funding": 0}, set()

                def verify(name, part, cutoffs):
                    if membership is not None and (not len(part["ms"]) or int(part["ms"].min()) != earliest[name]):
                        raise Gap(f"{name} disagrees with its certified first decision")
                    tally = dict(withheld) if name in met else withheld   # read for the winners list and again for the fit: counted once
                    met.add(name)
                    return witnessed_part(home, name, settled["closes"][name], part, cutoffs, ledger, actions, tally)

                history["settled_part"] = verify
                month_report["B_labels_withheld"] = withheld
                fitted = fit_history.teach_month(history, fixed, fixed["round_id"], start, obey=True, settled=True)
                if "winners" not in fitted and fitted["history"]["trees"] < teaching.TREES:
                    raise Gap(f"B's monthly model has fewer than {teaching.TREES} trees")
                books["B"].policy = strategy_selector.load_round(fitted)
            month_report["policies"] = {"A": fixed["model_version"], "B": fitted["model_version"], "B_cutoff_ms": fitted["cutoff_ms"],
                                        "B_fit_rows": fitted["fit_rows"], "B_validation_rows": fitted["validation_rows"]}
            last, offered = start - 1, {}
            observed = Counter(dict.fromkeys(counts[month], 0))
            tape = info["months"][month]
            for frame in frames(home / f"{month}.jsonl", tape["sha256"], check):
                now = stamp(frame["ms"], "quote clock")
                if not last < now < stop or (last < start and now - start > 10_000):
                    raise Gap(f"out-of-order quote clock or missing opening frame at {now}")
                while week <= now:
                    for account in books.values():
                        account.weeks.append(account.equity)
                    week += evidence.WEEK_MS
                px = quote_frame(frame, now, books["A"].paper)
                ledger.advance(frame, books, last, now)
                last = now
                observed.update(frames=1, **{key: len(frame.get(key, ())) for key in ("offers", "charges", "posts")})
                for account in books.values():
                    account.quote(px, now, frame)
                for offer in frame["offers"]:
                    if membership is not None:
                        admit_offer(offer, membership[month], now, roster_ids)
                    inst, cutoff = offer["inst"], offer["cutoff_ms"]
                    if cutoff <= offered.get(inst, -1):
                        raise Gap(f"{inst} repeated or out-of-order decision minute")
                    offered[inst] = cutoff
                    for account in books.values():
                        account.offer(offer, px, now, frame, recipes, cap)
            if observed != counts[month]:
                raise Gap("event counts differ from the monthly source coverage")
            if stop - last > 10_000:
                raise Gap("missing closing quote clock")
            month_report.update(status="complete", accounts={name: account.snapshot() for name, account in books.items()})
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError, RuntimeError) as error:
            report["gaps"][month] = _gap_text(error, 250)
            break

    if any(row["status"] != "complete" for row in report["months"].values()):
        return report, None
    for account in books.values():
        account.weeks.append(account.equity)
    pending = {name: [] for name in books}
    for (inst, charged), held in ledger.holders.items():
        if not ledger.publications[inst, charged]:
            for account, position in held:
                pending[account.book["name"]].append({"ref": position["ref"], "inst": inst, "charge_ms": charged})
    report["final"] = {name: {**account.snapshot(), "marked_net_usd": account.equity - account.book["money"],
                              "net_usd": (account.equity - account.book["money"]
                                          if not account.pending and not account.book["positions"] else None),
                              "week_end_equity_usd": account.weeks[1:], "entries": account.entries,
                              "closes": account.closes, "funding_posts": account.posts, "unpublished_charges": pending[name]}
                       for name, account in books.items()}
    if any(account.pending for account in books.values()):
        report["gaps"]["funding"] = "At least one eligible charge had no publication before the exam ended."
    if any(account.book["positions"] for account in books.values()):
        report["gaps"]["closing"] = "At least one book still held positions at the end of the exam."
    if report["gaps"]:
        return report, None
    report["status"] = "complete"
    if comparison is None:
        report["selection"] = selection(books, looks, benchmark)
    return report, None
