"""Pinned ordered execution evidence for the offline five-arm comparison."""

from dataclasses import asdict, replace
from math import fsum, isclose, isfinite
import json

from engine.learning import compass_comparison, compass_exit_opt as opt, compass_report, manifest
from engine.learning.paired_exits import label_status

_SCOPE = {"source_pin", "cost_model_id", "risk_pin", "window", "cutoff_ms", "cap", "protected"}


def produce(scope, records):
    """Seal caller-captured records for the exact evaluation scope.

    Each record contains action (opportunity, strategy, settings, exit), sample
    (including an independently captured control fill), and evidence_pin (the
    immutable capture receipt). Optional bars and close_fills use the position
    history format. Close fills must be independently executable for the full
    position and priced under the scope's cost model. Availability covers all
    included evidence. The collector attests to completeness and action parity.
    """
    if set(scope) != _SCOPE:
        raise ValueError("invalid comparison evidence scope")
    start, stop = scope["window"]
    if (any(type(v) is not int for v in (start, stop, scope["cutoff_ms"], scope["cap"]))
            or not 0 <= start < stop <= scope["cutoff_ms"] or scope["cap"] <= 0
            or not all(isinstance(scope[k], str) and scope[k]
                       for k in ("source_pin", "cost_model_id", "risk_pin"))):
        raise ValueError("invalid comparison evidence scope")
    rows = []
    for record in records:
        sample = record["sample"]
        action = record["action"]
        if (len(action) != 4 or not all(isinstance(value, str) and value for value in action)
                or not isinstance(record["evidence_pin"], str) or not record["evidence_pin"]
                or sample.entry.native_costs is not None or sample.entry.strategy != action[1] or not action[0].endswith(f":{sample.entry.entry_ms}")
                or not start <= sample.entry.entry_ms < stop):
            raise ValueError("invalid execution path identity")
        timeout = sample.entry.timeout_ms
        timestamps = (sample.entry.entry_ms, sample.entry.regime_available_ms,
                      sample.available_ms, *(mark.ms for mark in sample.marks))
        if (any(type(ms) is not int for ms in timestamps) or sample.original is None
                or (timeout is not None and type(timeout) is not int)
                or type(sample.original.ms) is not int or any(type(mark.force_exit) is not bool for mark in sample.marks)):
            raise ValueError("invalid execution path timestamps or event")
        if sample.original.accounting_ms is not None or any(mark.accounting_ms is not None for mark in sample.marks):
            raise ValueError("historical execution evidence cannot use native accounting times")
        control = opt._control_fill(sample)
        if control.reason != sample.original.reason:
            raise ValueError("independent control reason mismatch")
        if any(mark.force_exit or (timeout is not None and mark.ms >= timeout) for mark in sample.marks[:-1]):
            raise ValueError("ordered path extends beyond its terminal observation")
        payload = asdict(sample)
        if sample.evidence_through_ms is None:
            del payload["evidence_through_ms"]
        rows.append({**record, "sample": payload})
    rows.sort(key=lambda row: row["action"])
    if len({tuple(row["action"]) for row in rows}) != len(rows):
        raise ValueError("duplicate comparison execution path")
    body = json.loads(json.dumps({"schema": 1, "scope": scope, "records": rows}, allow_nan=False))
    return {**body, "pin": manifest.digest(body)}


def captured_record(action, receipt_dir, digest, *, trade_ref):
    """Reject native Demo receipts at the historical replay boundary."""
    from engine.learning.compass_exit_capture import load_sample

    sample, reason = load_sample(receipt_dir, digest, trade_ref=trade_ref)
    if sample is None:
        return None, reason
    return None, "native Demo receipts require prospective paired evaluation"


def read(artifact, *, scope, pin):
    """Verify against the independent expected artifact pin and evaluation scope."""
    body = {key: value for key, value in artifact.items() if key != "pin"}
    if (artifact.get("pin") != pin or manifest.digest(body) != pin or body.get("schema") != 1
            or manifest.digest(body.get("scope")) != manifest.digest(scope)):
        raise ValueError("comparison path pin or scope mismatch")
    from engine.learning.compass_exit_round import decode_sample

    records = [{**row, "sample": replace(decode_sample(row["sample"]),
                                        evidence_through_ms=row["sample"].get("evidence_through_ms"))}
               for row in body["records"]]
    verified = produce(scope, records)
    if verified["pin"] != pin:
        raise ValueError("invalid comparison path artifact")
    return PathReader(verified["scope"], pin, records)


class PathReader:
    def __init__(self, scope, pin, records):
        self.scope = scope
        self.pin = pin
        self.records = {tuple(row["action"]): row for row in records}
        self.missing = {}

    def _record(self, opportunity, action, arm):
        row = self.records.get(action)
        if row is None:
            self.missing[(arm, action)] = "missing independently pinned ordered execution path"
            return None
        sample = row["sample"]
        ms = opportunity["decision_ms"]
        status = label_status(ms, sample.marks[-1].ms, sample.available_ms,
                              self.scope["cutoff_ms"], self.scope["protected"])
        if sample.entry.entry_ms != ms or status != "eligible":
            self.missing[(arm, action)] = "execution path outside eligible as-of scope"
            return None
        return row

    def adapters(self, *, numeric_fits, position_snapshot=None):
        """Return keyword arguments for evaluate under the scope passed to read."""
        from engine.learning.compass_position_round import load_shadow

        fits = {compass_comparison.numeric_exit_id(fit): fit for fit in numeric_fits}
        cohorts = {(fit.strategy, fit.regime): fit for fit in fits.values()}

        controls = {}

        def exit_sample(opportunity, choice):
            action = compass_report.action(opportunity["opportunity_id"], choice)
            row = self._record(opportunity, action, "C/D")
            if row:
                sample = row["sample"]
                entry = sample.entry
                fit = cohorts.get((entry.strategy, entry.regime))
                if fit and entry.timeout_ms is None:
                    try:
                        opt.replay_exit(sample, opt.demo_exit_rules(entry, fit, mode="demo"))
                    except ValueError as error:
                        self.missing[("C/D", action)] = str(error)
                        return None
                controls[action[:3]] = action
                return sample
            return None

        def position(opportunity, choice, control):
            action = compass_report.action(opportunity["opportunity_id"], choice)
            fit = fits.get(action[3])
            if fit:
                lookup = controls.get(action[:3])
                if lookup is None:
                    self.missing[("E", action)] = "missing numeric control path"
                    return None
            else:
                lookup = action
            row = self._record(opportunity, lookup, "E")
            if row is None:
                return None
            if row["sample"].entry.side != compass_report.signal_side(opportunity, choice):
                self.missing[("E", action)] = "position path changed pinned side"
                return None
            try:
                return self._position(row, choice, fit, model, control)
            except ValueError as error:
                self.missing[("E", action)] = str(error)
                return None

        model = load_shadow(position_snapshot) if position_snapshot is not None else None
        adapter = None
        if model is not None:
            frozen = position_snapshot["fit_cutoff_ms"]
            if type(frozen) is not int or not 0 <= frozen < self.scope["window"][0]:
                raise ValueError("position snapshot must precede evaluation")
            adapter = compass_comparison.FrozenAdapter(
                manifest.digest([position_snapshot["version"], self.pin]), frozen, position, with_baseline=True)
        binding = (self.pin, manifest.digest(self.scope))
        exit_sample.missing = position.missing = self.missing
        exit_sample.comparison_path = binding
        position.comparison_path = binding
        return {"exit_sample": exit_sample, "position": adapter}

    def _position(self, row, choice, fit, model, control, *, demo=False):
        from engine.learning import compass_position as pos

        sample = row["sample"]
        entry = sample.entry
        rules = opt.demo_exit_rules(entry, fit, mode="demo")
        if fit and (entry.strategy, entry.regime) != (fit.strategy, fit.regime):
            raise ValueError("numeric control cohort mismatch")
        baseline = opt.replay_exit(sample, rules)
        if (control.get("entry_id") != entry.entry_id or control["closed_ms"] != baseline.ms
                or not isclose(control["net_bps"], baseline.net_bps, rel_tol=0, abs_tol=0.01)):
            raise ValueError("position path failed optimized control parity")
        detail = control.get("exit_evidence") or {}
        if ((detail.get("entry") and detail["entry"][1] != entry.price)
                or (detail.get("protection") or {}).get("stop", entry.stop_price) != entry.stop_price):
            raise ValueError("position path changed pinned entry or stop")
        bars = row.get("bars")
        if bars is None:
            raise ValueError("missing closed position prefix evidence")
        if any(a["ts"] >= b["ts"] for a, b in zip(bars, bars[1:])):
            raise ValueError("position bars must be strictly ordered")
        side = "long" if entry.side == 1 else "short"
        source = "demo" if demo else "replay"
        history = {"position_id": entry.entry_id, "source": source, "opened_ms": entry.entry_ms,
                   "as_of_ms": sample.available_ms, "entry_px": entry.price, "side": side,
                   "closed_ms": baseline.ms, "bars": bars}
        fills = row.get("close_fills", ())
        if any(a["ts"] >= b["ts"] for a, b in zip(fills, fills[1:])):
            raise ValueError("position fills must be strictly ordered")
        exit_ms, price, net = baseline.ms, baseline.price, baseline.net_bps
        count = 0
        prefix = sum(bar["ts"] < entry.entry_ms for bar in bars)
        for features in pos.observations(history):
            if demo and not (bars[count + prefix].get("confirmed") is True
                             or bars[count + prefix].get("confirm") == "1"):
                raise ValueError("missing confirmed closed position bar")
            count += 1
            decision = features["decision_ms"]
            proposal = pos.propose(model, features, {"stop_px": entry.stop_price, "side": side})
            if proposal["action"] != "close":
                continue
            fill = next((fill for fill in fills if fill["ts"] == decision), None)
            if (fill is None or not decision <= fill["available_ms"] <= sample.available_ms):
                raise ValueError("missing as-of executable position close")
            if demo and (fill.get("executable") is not True
                         or not isclose(fill.get("qty", 0), entry.native_costs.qty, rel_tol=1e-12)):
                raise ValueError("missing full-size executable position close")
            if any(mark.ms == decision for mark in sample.marks):
                raise ValueError("position close ordering relative to same-time marks is unknown")
            native = entry.native_costs
            marks = [mark for mark in sample.marks if mark.ms < decision]
            if native:
                next_mark = next((mark for mark in sample.marks if mark.ms > decision), None)
                if demo and next_mark and next_mark.funding_cash:
                    raise ValueError("funding ordering at position close is unknown")
                cost = (native.fee_in + native.qty * fill["price"] * native.fee_out / native.notional) * 10_000
                funding = sum(mark.funding_cash for mark in marks) / native.notional * 10_000
            else:
                cost = entry.fee_bps + entry.spread_bps
                funding = -entry.side * sum(mark.funding_bps for mark in marks)
            if (not isclose(fill["cost_bps"], cost, rel_tol=0, abs_tol=1e-8)
                    or not isclose(fill["funding_bps"], funding, rel_tol=0, abs_tol=1e-8)):
                raise ValueError("position close changed pinned costs or funding")
            exit_ms, price, net = decision, fill["price"], pos._net(fill, entry.price, entry.side)
            break
        first_close = (-(-entry.entry_ms // pos.MINUTE_MS) + 1) * pos.MINUTE_MS
        if exit_ms == baseline.ms and count != len(range(first_close, baseline.ms, pos.MINUTE_MS)):
            raise ValueError("incomplete closed position prefix")
        gross = entry.side * (price / entry.price - 1) * 10_000
        mfe = max((entry.side * (m.price / entry.price - 1) * 10_000
                   for m in sample.marks if m.ms < exit_ms), default=0.0)
        return {**choice, "entry_id": entry.entry_id, "source": source, "closed_ms": exit_ms,
                "label_end_ms": exit_ms, "available_ms": sample.available_ms, "net_bps": net,
                "gross_bps": gross, "mfe_bps": max(mfe, gross, 0), "risk_pin": self.scope["risk_pin"],
                "cost_model_id": self.scope["cost_model_id"], "net_cost_basis": "native Demo cash" if demo else "published simulated net"}

DEMO_COST_MODEL = "native_demo_cash_v1"


def demo_source_pin(controls):
    """Pin roster, independent settlement identities and optional execution evidence."""
    rows = [{key: value for key, value in control.items() if key != "receipt_dir"}
            for control in controls]
    return manifest.digest(sorted(rows, key=lambda row: row["identity"]["ref"]))


def evaluate_demo(scope, controls, *, exit_snapshot, exit_pin, position_snapshot=None, position_pin=None):
    """Evaluate frozen exit policies conditional on independently settled Demo entries.

    The caller supplies independent trade identities and a pinned roster under
    the observed risk/cap contract. No arm carries positions into another entry
    decision. Optional confirmed bars and full-size fills belong to the same
    pinned roster as the receipts.
    """
    from engine.learning.compass_exit_capture import load_sample
    from engine.learning.compass_exit_round import validated
    from engine.learning.compass_position_round import load_shadow

    controls = tuple(controls)
    start, stop = scope["window"]
    frozen, cutoff, cap = (scope[key] for key in ("frozen_ms", "cutoff_ms", "cap"))
    if (set(scope) != _SCOPE | {"frozen_ms"}
            or any(type(value) is not int for value in (start, stop, frozen, cutoff, cap))
            or not 0 <= frozen < start < stop <= cutoff or cap <= 0 or not scope["risk_pin"]
            or scope["cost_model_id"] != DEMO_COST_MODEL
            or scope["source_pin"] != demo_source_pin(controls)
            or not exit_pin or exit_snapshot.get("version") != exit_pin):
        raise ValueError("invalid pinned prospective Demo comparison scope")
    fitted = validated(exit_snapshot)
    fits = {(fit.strategy, fit.regime): fit for fit in fitted}
    validation_start, validation_end = exit_snapshot["validation"]
    if (not 0 <= validation_start < validation_end <= frozen or len(fits) != len(fitted)
            or any(not 0 < fit.holdout_start_ms < fit.holdout_end_ms <= frozen or fit.knob not in opt.KNOBS
                   or getattr(fit.rules, fit.knob) is None for fit in fitted)):
        raise ValueError("Demo exit policy was not frozen before evaluation")
    model = None
    if position_snapshot is not None:
        if (not position_pin or position_snapshot.get("version") != position_pin
                or not 0 <= position_snapshot["fit_cutoff_ms"] <= frozen):
            raise ValueError("Demo position policy was not frozen before evaluation")
        model = load_shadow(position_snapshot)

    reader = PathReader(scope, scope["source_pin"], ())
    rows = []
    seen = set()
    for control in controls:
        identity, action = control["identity"], tuple(control["action"])
        ref = identity["ref"]
        if ref in seen:
            raise ValueError("duplicate Demo control")
        seen.add(ref)
        row = {"ref": ref, "decision_ms": identity.get("decision_ms"), "opened_ms": identity.get("opened_ms"),
               "control": None, "optimized": None, "position": None, "missing": {}}
        rows.append(row)
        try:
            required = {"ref", "decision_ms", "opened_ms", "strategy", "round_settings_id", "exit_variant",
                        "policy_hash", "round_decision_id", "side", "entry", "qty", "notional",
                        "fee_in", "fee_out", "fill_ms", "processed_ms", "exit", "net"}
            if not required <= identity.keys() or not all(identity[key] for key in (
                    "ref", "policy_hash", "round_decision_id")):
                raise ValueError("missing independently verified Demo identity or settlement")
            decision, opened = identity["decision_ms"], identity["opened_ms"]
            if (type(decision) is not int or type(opened) is not int or not start <= decision <= opened < stop
                    or action != tuple(identity[k] for k in ("strategy", "round_settings_id", "exit_variant"))
                    or control.get("risk_pin") != scope["risk_pin"] or control.get("cap") != cap
                    or control.get("cost_model_id") != DEMO_COST_MODEL):
                raise ValueError("Demo control outside pinned decision, action, risk or cost scope")
            sample, reason = load_sample(control["receipt_dir"], control["evidence_pin"], trade_ref=ref,
                                         expected_identity=identity)
            if sample is None:
                raise ValueError(reason)
            entry = sample.entry
            if (entry.entry_id != ref or entry.entry_ms != opened or entry.native_costs is None
                    or entry.regime_available_ms > decision):
                raise ValueError("Demo receipt lacks matching native entry, decision context or cost basis")
            opt._control_fill(sample)
            if label_status(decision, sample.marks[-1].ms, sample.available_ms, cutoff, scope["protected"]) != "eligible":
                raise ValueError("Demo control path outside eligible as-of scope")
        except (ValueError, KeyError, TypeError, IndexError) as error:
            row["missing"].update(dict.fromkeys(("control", "optimized", "position"), str(error)))
            continue
        row["control"] = asdict(sample.original)
        try:
            fit = fits.get((entry.strategy, entry.regime))
            if (list(action) not in exit_snapshot["actions"] or fit is None
                    or (entry.ordinary_protection and (fit.ordinary_factor is None
                        or not isfinite(fit.ordinary_factor) or fit.ordinary_factor <= 0))):
                raise ValueError("missing matching frozen numeric exit policy")
            optimized = opt.replay_exit(sample, opt.demo_exit_rules(entry, fit, mode="demo"))
        except (ValueError, TypeError) as error:
            row["missing"].update(dict.fromkeys(("optimized", "position"), str(error)))
            continue
        row["optimized"] = asdict(optimized)
        if model is None:
            row["missing"]["position"] = "missing fitted frozen position policy"
            continue
        try:
            row["position"] = reader._position(
                {**control, "sample": sample}, {}, fit, model,
                {"entry_id": ref, "closed_ms": optimized.ms, "net_bps": optimized.net_bps}, demo=True)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            row["missing"]["position"] = str(error)

    def paired(left, right):
        deltas = [row[right]["net_bps"] - row[left]["net_bps"] for row in rows
                  if row[left] is not None and row[right] is not None]
        return {"settled_pairs": len(deltas), "unknown_pairs": len(rows) - len(deltas),
                "settled_net_delta_bps": fsum(deltas) if deltas else None,
                "net_delta_bps": fsum(deltas) if deltas and len(deltas) == len(rows) else None}

    return {"scope": dict(scope), "kind": "prospective_demo_paired_exits", "exit_pin": exit_pin,
            "position_pin": position_pin, "controls": rows,
            "comparisons": {"optimized-control": paired("control", "optimized"),
                            "position-optimized": paired("optimized", "position")}}
