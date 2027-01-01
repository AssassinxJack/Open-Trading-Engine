"""Read settled paper outcomes tied to an immutable round decision."""

from collections import Counter, defaultdict
from dataclasses import asdict
import math
from pathlib import Path

from engine.core.state import read_json_object
from engine.demo import compass_journal, round_accounts
from engine.learning import compass_exit_capture, demo_selector_rows, evidence, holdout, manifest as identities, paper_experiments


def _time(value):
    return type(value) is int and value > 0


def _decisions(path):
    return {row["decision_id"]: row for row in compass_journal.read_decisions(path, fill="paper", strict=True)}


def _position_path(trade, row_id, cutoff, available, outcome, shadow=None):
    """Project a settled, account-bound trade into position-model evidence."""
    path, events = trade.get("round_position_path"), trade.get("funding_events")
    if not isinstance(path, dict) or path.get("schema") != 1 or not isinstance(events, dict):
        return None
    bars, touches = path.get("bars"), path.get("touches")
    opened, closed = trade["opened_ms"], trade["closed_ms"]
    entry, exit_price, notional = (trade.get(key) for key in ("entry", "exit", "notional"))
    finite = demo_selector_rows._finite
    if (not isinstance(bars, list) or not isinstance(touches, list) or not bars
            or not all(finite(value) and value > 0 for value in (entry, exit_price, notional))
            or outcome["gross_bps"] is None
            or not math.isclose(trade["qty"] * entry, notional, rel_tol=1e-12)):
        return None
    settlements = trade["funding_settlements"]
    if (events.keys() != {str(ts) for ts in settlements}
            or any(not finite(value) for value in events.values())
            or not math.isclose(sum(events.values()), trade["funding"], rel_tol=0.0, abs_tol=1e-8)):
        return None
    minute = paper_experiments.MINUTE
    observed = {}
    last_bar = opened - 1
    for bar in bars:
        if not isinstance(bar, dict):
            return None
        ts, at = bar.get("ts"), bar.get("available_ms")
        prices = [bar.get(key) for key in ("o", "h", "l", "c")]
        if (not _time(ts) or not _time(at) or ts % minute or not opened <= ts or ts <= last_bar
                or not ts + minute <= at < ts + 2 * minute or at > trade["processed_ms"]
                or not all(finite(price) and price > 0 for price in prices)
                or not (prices[2] <= min(prices[0], prices[3]) <= max(prices[0], prices[3]) <= prices[1])):
            return None
        last_bar = ts
        observed[ts + minute] = at
    labels = []
    shadow_quote_close = None
    last = opened
    for touch in touches:
        if not isinstance(touch, dict) or touch.get("basis", "hypothetical_quote") != "hypothetical_quote":
            return None
        ts, price, cost, bar, quote = (touch.get(key) for key in (
            "ts", "price", "cost_bps", "bar_cutoff_ms", "quote_ms"))
        bid, ask, fee_in, fee_out = (touch.get(key) for key in ("bid", "ask", "fee_in", "fee_out"))
        if (not all(_time(value) for value in (ts, bar, quote)) or ts != observed.get(bar)
                or not bar <= quote <= ts or ts <= last or not finite(price) or price <= 0
                or not finite(cost) or cost < 0 or not all(finite(value) for value in (bid, ask, fee_in, fee_out))
                or not 0 < bid <= ask or min(fee_in, fee_out) < 0
                or price != (bid if trade["side"] == "long" else ask)
                or cost != (fee_in + price / entry * fee_out) * 10_000):
            return None
        last = ts
        if ts < closed:
            funding = sum(events[str(settled)] for settled in settlements if settled <= ts)
            label = {"ts": ts, "quote_ms": quote, "price": price, "cost_bps": cost,
                     "funding_bps": funding / notional * 10_000}
            labels.append(label)
            proposal = touch.get("shadow")
            if (shadow_quote_close is None and shadow and shadow.get("status") == "fitted" and isinstance(proposal, dict)
                    and proposal.get("version") == shadow["version"] and proposal.get("action") == "close"):
                direction = 1 if trade["side"] == "long" else -1
                net = direction * (price / entry - 1) * 10_000 - cost + label["funding_bps"]
                shadow_quote_close = {"version": shadow["version"], "ts": ts, "hypothetical_net_bps": net,
                                      "control_net_bps": outcome["net_bps"]}
    return {"position_id": row_id, "source": "demo", "opened_ms": opened, "side": trade["side"],
            "entry_px": entry, "as_of_ms": cutoff, "bars": bars, "closed_ms": closed,
            "label_end_ms": available, "quote_labels": labels, "full_size_close_status": "unavailable",
            **({"shadow_quote_close": shadow_quote_close} if shadow_quote_close else {}),
            "exit_fill": {"ts": closed, "price": exit_price, "cost_bps": -outcome["fees_bps"],
                          "funding_bps": outcome["funding_bps"], "available_ms": available}}


def _eligible(trade, manifest, decisions, receipts, cutoff, windows):
    from engine.decisions.round_decision import number
    from engine.learning.strategy_registry import NATIVE_EXITS, native as is_native

    decision_id = trade.get("round_decision_id")
    decision = decisions.get(decision_id) if isinstance(decision_id, str) else None
    if not decision or not isinstance(selected := decision.get("selected"), dict):
        return None, "missing_or_conflicting_decision"
    if trade.get("why") == paper_experiments.OWNER_REASON:
        return None, "closed_by_the_owner"   # no exit rule made this result, so none is judged on it
    policy = manifest["policy"]
    action = tuple(selected.get(k) for k in ("strategy", "settings_id", "exit_variant"))
    pinned = any(action[:2] == (a["strategy"], a["settings_id"]) and action[2] in a["allowed_exits"]
                 and selected.get("parameters") == a["parameters"] for a in policy["actions"])
    if (trade.get("account") != manifest["account"] or trade.get("policy_hash") != manifest["policy_hash"]
            or decision.get("policy_hash") != manifest["policy_hash"]
            or trade.get("round_model_version") != policy["model_version"]
            or decision.get("model_version") != policy["model_version"]
            or decision.get("fill") != "paper" or decision.get("inst") != trade.get("inst")
            or decision.get("decision_ms") != trade.get("decision_ms")
            or selected.get("strategy") != trade.get("strategy")
            or selected.get("settings_id") != trade.get("round_settings_id")
            or selected.get("exit_variant") != trade.get("exit_variant") or not pinned):
        return None, "decision_binding"
    made, opened, closed, processed = (trade.get(k) for k in ("decision_ms", "opened_ms", "closed_ms", "processed_ms"))
    observed, ref, inst = decision.get("observed_ms"), trade.get("ref"), trade.get("inst")
    bar = trade.get("round_bar_cutoff_ms")
    if closed is None:
        return None, "open"
    if (not all(_time(t) for t in (bar, made, opened, closed, processed, observed)) or not isinstance(inst, str)
            or not manifest["completed_ms"] <= bar <= made <= opened <= observed < closed <= processed
            or bar != decision.get("bar_cutoff_ms") or opened >= bar + paper_experiments.MINUTE
            or trade.get("fill_ms") != closed or trade.get("limit") or trade.get("mirror") or trade.get("twin_of")
            or ref != f"{manifest['account_id']}:{bar}:{inst}"):
        return None, "invalid_timing_or_fill"
    native = is_native(action[2])
    if native != (action[0] in NATIVE_EXITS):
        return None, "exit_plan_binding"
    native_plan = trade.get("round_native_plan")
    if native:
        recipe = manifest["exit_recipes"].get(action[2]) or {}
        hold = recipe.get("max_hold_minutes")
        if (recipe.get("exit_rule") != action[2] or type(hold) is not int or hold <= 0
                or not isinstance(native_plan, dict) or native_plan != decision.get("round_native_plan")
                or native_plan.get("recipe_sha256") != round_accounts.digest(recipe)
                or native_plan.get("deadline_ms") != native_plan.get("until", bar + hold * paper_experiments.MINUTE)
                or not bar < native_plan["deadline_ms"] <= bar + hold * paper_experiments.MINUTE
                or any((number(native_plan.get(k)) or 0) <= 0 for k in ("stop", "atr", "ref"))
                or "tp" not in native_plan or (native_plan["tp"] is not None and (number(native_plan["tp"]) or 0) <= 0)):
            return None, "exit_plan_binding"
    elif native_plan is not None or decision.get("round_native_plan") is not None:
        return None, "exit_plan_binding"
    atr_plan = trade.get("round_exit_plan")
    if atr_plan is not None or decision.get("round_exit_plan") is not None:
        recipe = manifest["exit_recipes"].get(action[2])
        if (native or not isinstance(atr_plan, dict) or atr_plan != decision.get("round_exit_plan")
                or recipe is None or atr_plan.get("recipe_sha256") != round_accounts.digest(recipe)
                or (number(atr_plan.get("stop")) or 0) <= 0 or "tp" not in atr_plan
                or (atr_plan["tp"] is not None and (number(atr_plan["tp"]) or 0) <= 0)
                or "deadline_ms" not in atr_plan or (atr_plan["deadline_ms"] is not None
                    and (number(atr_plan["deadline_ms"]) is None or atr_plan["deadline_ms"] <= opened))):
            return None, "exit_plan_binding"
    if processed >= cutoff:
        return None, "future"
    if any(bar < end and start <= processed for start, end in windows):
        return None, "holdout_or_real_trade_embargo"
    matures = processed + evidence.EMBARGO_MS
    if matures >= cutoff:
        return None, "immature"
    cover = receipts.get(ref)
    if (cover is None or (cover.get("inst"), cover.get("from_ms"), cover.get("through_ms")) != (inst, opened, closed)
            or not demo_selector_rows._funding(trade, cover, cutoff)):
        return None, "funding_unverified"
    available = max(matures, cover["observed_ms"])
    if available >= cutoff:
        return None, "immature"
    side = trade.get("side")
    if side not in ("long", "short") or (outcome := demo_selector_rows._outcome(trade, side)) is None:
        return None, "invalid_outcome"
    opportunity = {k: decision.get(k) for k in ("opportunity_id", "decision_ms", "market", "signals")}
    signals = opportunity["signals"]
    if (opportunity["opportunity_id"] != f"okx:{inst}:{bar}"
            or decision_id != identities.digest([policy["model_version"], opportunity["opportunity_id"], made])):
        return None, "decision_binding"
    if (not isinstance(signals, list) or not any(isinstance(s, dict) and s.get("strategy") == selected["strategy"]
            and s.get("settings_id") == selected["settings_id"] and isinstance(s.get("inputs"), dict)
            and s["inputs"].get("side") == (1 if side == "long" else -1) for s in signals)
            or not isinstance(opportunity["opportunity_id"], str)):
        return None, "missing_signal"
    row_id = round_accounts.digest({"opportunity_id": opportunity["opportunity_id"],
                                    **{k: selected[k] for k in ("strategy", "settings_id", "exit_variant")}})
    position = _position_path(trade, row_id, cutoff, available, outcome, manifest.get("position_shadow"))
    return {"source": "demo", "row_id": row_id, "round_id": manifest["round_id"],
            "decision_id": decision_id, "model_version": policy["model_version"], "opportunity": opportunity,
            **{k: selected[k] for k in ("strategy", "settings_id", "exit_variant")},
            **({"round_native_plan": native_plan} if native else {}),
            **({"position_path": position} if position else {}),
            "closed_ms": closed, "label_end_ms": processed, "available_ms": available, **outcome}, None


EXIT_IDENTITY = ("ref", "round_decision_id", "round_settings_id", "strategy", "policy_hash", "decision_ms",
                 "opened_ms", "side", "entry", "fill_ms", "exit", "why", "exit_source", "round_model_version",
                 "round_bar_cutoff_ms", "exit_variant", "round_native_plan", "round_exit_plan")


def _exit_control(trade):
    fields = ("qty", "notional", "fee_in", "fee_out", "processed_ms", "round_exit_net")
    if (not all(demo_selector_rows._finite(trade.get(key)) for key in fields)
            or not math.isclose(trade["round_exit_net"], trade["net"], rel_tol=0.0, abs_tol=1e-6)):
        return None
    identity = {key: trade[key] for key in (*EXIT_IDENTITY, *fields[:-1]) if key in trade}
    identity["net"] = trade["round_exit_net"]
    if witness := trade.get("round_position_path"):
        identity["position_path_sha256"] = round_accounts.digest(witness)
    return identity


def _exit_sample(trade, row, digest, directory, cutoff, windows, shadow):
    from engine.learning.compass_exit_capture import load_sample

    identity = _exit_control(trade) or {key: trade[key] for key in EXIT_IDENTITY if key in trade}
    sample, _ = load_sample(directory, digest, trade_ref=trade["ref"], expected_identity=identity)
    if sample is None:
        return None
    entry, original = sample.entry, sample.original
    terminal = sample.marks[-1].ms
    accounted = original.ms if original.accounting_ms is None else original.accounting_ms
    plan = trade.get("round_exit_plan") or trade.get("round_native_plan") or {}
    if (sample.available_ms is None or not accounted <= original.ms <= sample.available_ms < cutoff
            or any(entry.entry_ms < stop and start <= max(terminal, sample.available_ms) for start, stop in windows)
            or entry.entry_ms != trade["opened_ms"] or entry.strategy != row["strategy"]
            or entry.price != trade.get("entry") or entry.side != (1 if trade["side"] == "long" else -1)
            or entry.stop_price != plan.get("stop") or entry.timeout_ms != plan.get("deadline_ms")
            or accounted != trade["closed_ms"] or original.price != trade.get("exit")
            or not math.isclose(original.net_bps, row["net_bps"], rel_tol=0.0, abs_tol=0.01 / trade["notional"])):
        return None
    result = {"receipt_sha256": digest, "sample": asdict(sample)}
    if shadow:
        from engine.learning.compass_exit_round import evaluate_shadow

        action = row["strategy"], row["settings_id"], row["exit_variant"]
        if evaluated := evaluate_shadow(shadow, sample, action):
            result["shadow_evaluation"] = evaluated
    return result


def read(root, cutoff_ms, *, holdout_windows=()):
    """Return a repeatable, strictly as-of-cutoff fit input and exclusion counts."""
    from engine.learning.compass_cmom import demo_matches
    from engine.market.live_inputs import symbol

    windows = tuple(holdout_windows)
    if not _time(cutoff_ms) or any(not (_time(lo) and _time(hi) and lo < hi) for lo, hi in windows):
        raise ValueError("invalid paper evidence cutoff or holdout")
    out = Path(root) / "logs" / "paper_lab"
    exclusions = Counter()
    accounts, decisions, seen = {}, {}, set()
    for path in round_accounts.manifests(root):
        try:
            manifest = round_accounts.read(path)
            cid = manifest["account_id"]
            accounts[cid] = manifest
            decisions[cid] = _decisions(out / "decisions" / f"{cid}.jsonl")
        except (OSError, ValueError, KeyError, TypeError):
            exclusions["invalid_account"] += 1
    receipts = demo_selector_rows.funding_receipts(out, cutoff_ms)
    receipt_dir = out / compass_exit_capture.RECEIPTS
    book = read_json_object(out / "lab.json") or {}
    exit_receipts = {a["experiment_id"]: a["round_exit_receipts"] for a in book.get("accounts", ())
                     if isinstance(a, dict) and isinstance(a.get("experiment_id"), str)
                     and a.get("experiment_hash") == accounts.get(a["experiment_id"], {}).get("policy_hash")
                     and isinstance(a.get("round_exit_receipts"), dict)}
    closes = defaultdict(list)
    for trade in compass_journal.read_trades(out, strict=True):
        if trade.get("round_model_version") is None:
            continue
        account_id = trade.get("experiment_id")
        manifest = accounts.get(account_id) if isinstance(account_id, str) else None
        if not manifest:
            exclusions["missing_account"] += 1
            continue
        row, reason = _eligible(trade, manifest, decisions[account_id], receipts, cutoff_ms, windows)
        if row is not None and row["strategy"] == "cmom":
            decision = decisions[account_id][row["decision_id"]]
            rank = decision.get("cmom_rank")
            coin = symbol(decision["inst"])
            side = 1 if trade["side"] == "long" else -1
            if demo_matches(root, rank, coin, decision["bar_cutoff_ms"], decision["decision_ms"], side):
                row["cmom_rank"], row["cmom_coin"], row["cmom_side"] = rank, coin, side
            else:
                reason = "cmom_weekly_rank_unverified"
        if isinstance(did := trade.get("round_decision_id"), str):
            seen.add((account_id, did))
        if reason:
            exclusions[reason] += 1
        else:
            plan = trade.get("round_exit_plan") or trade.get("round_native_plan")
            index_unavailable = False
            try:
                digest = compass_exit_capture.receipt_digest(receipt_dir, account_id, trade["ref"])
            except OSError:
                digest = None
                index_unavailable = True
            digest = digest or exit_receipts.get(account_id, {}).get(trade["ref"])
            control = _exit_control(trade)
            if control:
                row["exit_control"] = control
            if digest:
                sample = _exit_sample(trade, row, digest, receipt_dir,
                                      cutoff_ms, windows, manifest.get("exit_shadow"))
                if sample:
                    row["exit_sample"] = sample
                status = "verified" if sample else "receipt failed binding or cutoff checks"
            elif not plan:
                status = "missing frozen exit plan"
            elif row["strategy"] in compass_exit_capture.UNSUPPORTED:
                status = "unsupported strategy"
            elif index_unavailable:
                status = "retained exit receipt index unavailable"
            elif not trade.get("round_exit_regime"):
                status = "missing decision-time regime"
            else:
                status = "unsealed or no longer indexed"
            row["exit_receipt_status"] = status
            closes[row["row_id"]].append(row)
    exclusions["open"] += sum(row is not None and row.get("fill") == "paper" and _time(row.get("observed_ms"))
                              and row["observed_ms"] < cutoff_ms and (cid, did) not in seen
                              for cid, decisions_by_id in decisions.items() for did, row in decisions_by_id.items())
    rows = []
    for group in closes.values():
        fills, counts = {}, Counter()
        for row in group:
            fill = row["round_id"], row["decision_id"]
            counts[fill] += 1
            if fills.setdefault(fill, row) != row:
                fills[fill] = None
        clean = [row for row in fills.values() if row is not None]
        exclusions["conflicting_close"] += len(fills) - len(clean)
        if clean:
            # Several rounds can observe the same action. Use the first known mature label for that opportunity.
            rows.append(min(clean, key=lambda row: (row["available_ms"], row["round_id"])))
            exclusions["duplicate"] += sum(counts[row["round_id"], row["decision_id"]] for row in clean) - 1
    coverage = dict(Counter(row["exit_receipt_status"] for row in rows))
    return {"evidence_schema": compass_journal.EVIDENCE_SCHEMA,
            "cutoff_ms": cutoff_ms, "exit_coverage": coverage, "rows": sorted(rows, key=lambda row: (row["opportunity"]["decision_ms"], row["row_id"])),
            "exclusions": {reason: n for reason, n in sorted(exclusions.items()) if n}}
