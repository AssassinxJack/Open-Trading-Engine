"""Build unsigned B437 preparation bytes from an isolated, reviewed pre-exam export."""
import argparse
import hashlib
import json
import math
import re
import stat
import sys
from pathlib import Path

from engine.learning import comparison_costs, compass_windows, fit_history, holdout, manifest, paired_exam, paired_preparation, teaching

SEED_DOCUMENTS = ("plan", "listings", "lineage", "costs", "funding")
DOCUMENTS = (*SEED_DOCUMENTS, "incumbent", "position-limit")
READ_KINDS = {"candles", "metrics", "ranking", "outcomes"}
COIN = re.compile(r"[A-Z0-9]+USDT")
INSTRUMENT = re.compile(r"[A-Z0-9]+-USDT-SWAP")
Gap = paired_exam.Gap
stamp = paired_exam.stamp
number = paired_exam.number


def require(condition, reason):
    if not condition:
        raise Gap(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def plain(path, *, directory=False):
    """Reject redirects before following any component of the explicitly staged tree."""
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400
            and (directory or info.st_nlink == 1), f"{path.name} is not a plain staged {'directory' if directory else 'file'}")
    return path


def staged(home, name):
    pieces = name.split("/")
    for piece in pieces[:-1]:
        home = plain(home / piece, directory=True)
    return plain(home / pieces[-1])


def pinned(home, name, pin):
    require(paired_exam.SHA.fullmatch(pin), f"{name} has no trusted content pin")
    raw = staged(home, name).read_bytes()
    require(sha(raw) == pin, f"{name} differs from its reviewed bytes")
    return json.loads(raw)


def documents(home, anchor, deadline, opening, *, comparison=False):
    inventory = pinned(home, "inventory.json", anchor)
    require(inventory["schema"] == 1, "inventory schema differs")
    pins = inventory["documents"]
    wanted = SEED_DOCUMENTS if comparison else DOCUMENTS
    missing = set(wanted) - pins.keys()
    require(not missing, "missing reviewed sources: " + ", ".join(sorted(missing)))
    require(set(pins) == set(wanted), "inventory includes unsupported documents")
    for kind in wanted:
        pin, bound = pins[kind]
        limit = opening if kind in ("incumbent", "position-limit") else deadline
        require(paired_exam.SHA.fullmatch(pin) and (bound is None if kind == "plan" else
                0 <= stamp(bound, f"{kind} observation") < limit), f"{kind} has an unverified or late source bound")
    docs, errors = {}, []
    for kind in wanted:
        try:
            docs[kind] = pinned(home, f"{kind}.json", pins[kind][0])
        except paired_preparation.INPUT_ERRORS as error:
            errors.append(f"{kind}: {error}")
    require(not errors, "; ".join(errors))
    return docs, pins


def partitions(plan, listings, lineage, start, deadline, pins):
    """Validate the complete planned inventory before touching a part or a close sidecar."""
    months = fit_history.months(start, deadline)
    require(set(plan["months"]) == set(months), "plan must cover every learning month from January 2020")
    wanted = set()
    for month in months:
        coins = plan["months"][month]
        require(isinstance(coins, list) and coins and len(coins) == len(set(coins))
                and all(COIN.fullmatch(coin) for coin in coins), f"{month} lacks a reviewed coin roster")
        wanted.update((coin, month) for coin in coins)

    parts, basis, gaps = {}, {}, {}
    lifetimes, coins, used = {}, {}, set()
    for key, (seen, why) in sorted(lineage["gaps"].items()):
        coin, month = key.split()
        require(COIN.fullmatch(coin) and (coin, month) in wanted and key == f"{coin} {month}"
                and isinstance(why, str) and why.strip()
                and holdout._ms(month) <= stamp(seen, "gap observation") <= pins["lineage"][1],
                f"{key} has no bounded named gap")
        gaps[key] = why
        coins.setdefault(coin, {})[month] = None
    for name, fact in sorted(lineage["parts"].items()):
        match = paired_preparation.PART.fullmatch(name)
        require(match is not None, f"{name} is outside the history part allowlist")
        coin, month = match.groups()
        require((coin, month) in wanted and (coin, month) not in used and f"{coin} {month}" not in gaps,
                f"{coin} {month} has a duplicate or unplanned history part")
        used.add((coin, month))
        inst, on, off, seen = listings.get(f"{coin} {month}", (None,) * 4)
        lo = holdout._ms(month)
        hi = holdout._ms(holdout._month(holdout._index(month) + 1))
        require(isinstance(inst, str) and INSTRUMENT.fullmatch(inst)
                and max(lo, stamp(on, "listing start")) < min(hi, deadline, stamp(off, "listing end"))
                and 0 <= stamp(seen, "listing observation") <= pins["listings"][1],
                f"{coin} {month} lacks a timely, unique swap listing")
        life = inst, on, off, seen
        lifetimes[name] = life
        coins.setdefault(coin, {})[month] = [on, off]
        require(paired_exam.SHA.fullmatch(fact["sha256"]) and paired_exam.SHA.fullmatch(fact["closes_sha256"])
                and set(fact["reads"]) == READ_KINDS, f"{name} lacks part, close or dated source lineage")
        bounds = [seen]
        for kind, reads in fact["reads"].items():
            require(reads, f"{name} lacks {kind} input or omission lineage")
            for pin, event, observed in reads:
                require(paired_exam.SHA.fullmatch(pin) and 0 <= stamp(event, kind) <= stamp(observed, kind)
                        <= pins["lineage"][1], f"{name} has a late or unpinned {kind} input")
                bounds.append(observed)
        parts[name] = fact["sha256"]
        basis[name] = {"sha256": fact["sha256"], "last_observed_ms": max(bounds)}

    missing = sorted(f"{coin} {month}" for coin, month in wanted - used if f"{coin} {month}" not in gaps)
    require(not missing, "no part or named gap for " + ", ".join(missing))
    require(set(listings) == {f"{coin} {month}" for coin, month in used},
            "listings must match the admitted coin-month inventory")
    # Reject aliases claiming the same swap on overlapping parts of a calendar month.
    mapped = {(inst, paired_preparation.PART.fullmatch(name)[2]) for name, (inst, *_) in lifetimes.items()}
    require(len(mapped) == len(lifetimes), "ambiguous same-month swap mapping")
    return {"span": [start, deadline], "parts": parts, "coins": coins, "left_out": gaps}, basis, lifetimes


def fee_schedule(costs, bound):
    schedules = costs["fee_intervals"]
    for inst, intervals in schedules.items():
        previous_end = 0
        for on, off, seen, entity, tier, group, maker, taker in intervals:
            require(previous_end <= stamp(on, "fee start") < stamp(off, "fee end")
                    and 0 <= stamp(seen, "fee observation") <= bound
                    and all(isinstance(v, str) and v.strip() for v in (entity, tier, group))
                    and 0 <= number(maker, "maker rate") < 1 and 0 <= number(taker, "taker rate") < 1,
                    f"{inst} has ambiguous or unsupported dated fees")
            previous_end = off
    return schedules


def fill(leg, inst, schedule, quantity, observed):
    when, px, reference, fill_qty, book_ms, book_qty, book_pin, role, fee = leg
    when = stamp(when, "fill time")
    px, reference, book_qty, fee = (number(v, "fill evidence") for v in (px, reference, book_qty, fee))
    require(0 <= stamp(book_ms, "book time") <= when <= observed and 0 < min(px, reference)
            and 0 < quantity == number(fill_qty, "executed base quantity") <= book_qty and paired_exam.SHA.fullmatch(book_pin) and role in ("maker", "taker"),
            f"{inst} lacks a fill and book witness at {when}")
    rates = [row[-2 if role == "maker" else -1] for row in schedule if row[0] <= when < row[1] and row[2] <= when]
    require(len(rates) == 1 and math.isclose(fee, quantity * px * rates[0], rel_tol=1e-12, abs_tol=0),
            f"{inst} has no applicable exact {role} fee at {when}")
    return when, px, reference, rates[0]


def close_labels(name, part, proof, lifetime, schedules, ledger, coverage, calibration, baseline, bound, deadline):
    import numpy as np

    from engine.decisions.round_decision import FEATURES
    from engine.demo import fill_sim
    from engine.learning import outcomes

    inst, on, off, listing_seen = lifetime
    size = len(part["ms"])
    rows = proof["rows"]
    require(proof["instrument"] == inst and len(rows) == size and size > 0, "close witness does not cover the history rows")
    require(part["x"].shape == (size, len(FEATURES)) and part["at_names"].tolist() == list(fill_sim.AT)
            and part["at"].shape == (size, len(fill_sim.AT))
            and all(part[key].shape == (size,) and part[key].dtype.kind in "iu" for key in ("ms", "end", "known", "action"))
            and all(part[key].shape == (size,) for key in ("fixed", "stop", "range", "volume")),
            "invalid history row or pricing columns")
    actions = [tuple(action) for action in part["actions"].tolist()]
    require(all(strategy not in baseline or settings == baseline[strategy]
                for strategy, settings, _ in actions), "saved settings differ from the frozen baseline actions")
    side_at = FEATURES.index("side")
    covered_from, covered_to = coverage.get(inst, (None, None))
    require(0 <= stamp(covered_from, "funding coverage start") < stamp(covered_to, "funding coverage end") <= deadline,
            f"{inst} lacks a bounded funding interval")
    require(inst in schedules, f"{inst} lacks dated fee intervals")

    active, exact, identities = [], [], set()
    for i, row in enumerate(rows):
        decision, end, known, code = (int(part[key][i]) for key in ("ms", "end", "known", "action"))
        require(0 <= code < len(actions), "invalid saved action code")
        if actions[code][0] not in baseline:
            continue
        ms, action, side, features_at, observed, qty, entry_leg, exit_leg, charges = row
        side, qty = number(side, "fill side"), number(qty, "base quantity")
        observed = stamp(observed, "close observation")
        require(stamp(ms, "close decision") == decision and on <= decision < off and listing_seen <= decision
                and 0 <= stamp(features_at, "feature availability") <= decision
                and tuple(action) == actions[code]
                and (decision, actions[code]) not in identities
                and side in (-1, 1) and side == part["x"][i, side_at] and qty > 0,
                f"close witness conflicts with the identity or feature clock at {decision}")
        identities.add((decision, actions[code]))
        opened, entry, ref_in, fee_in = fill(entry_leg, inst, schedules[inst], qty, observed)
        closed, exit_, ref_out, fee_out = fill(exit_leg, inst, schedules[inst], qty, observed)
        require(decision <= opened <= closed <= end <= known <= bound < deadline
                and closed < off and covered_from <= opened <= closed < covered_to
                and closed <= observed <= known and math.isclose(qty * ref_in, calibration["size_usd"], rel_tol=1e-12),
                f"{inst} fill, size or funding coverage disagrees at {decision}")
        settled = ledger.label_costs(inst, opened, closed, charges, deadline)
        require(settled is not None and all(len(ledger.publications[inst, t]) == 1 for t in charges),
                f"{inst} has unpublished or revisable funding at {decision}; seed requires an immutable view")
        published, funding = settled
        require(max(end, observed, published) == known, f"{inst} settlement availability disagrees at {decision}")
        entry, exit_, fee_in, fee_out = paired_exam.dated_fill_values(name, closed, entry, exit_, fee_in, fee_out)
        net = paired_exam.settled_net_bps(side, entry, exit_, fee_in, fee_out, funding)

        # Reconcile the stock seed basis and each independent cost term. Offsetting errors cannot pass.
        fixed = float(part["fixed"][i])
        stock = fill_sim.costs_of(calibration, str(part["coin"]), dict(zip(fill_sim.AT, part["at"][i].tolist())),
                                  side, fixed, outcomes.COST, bool(part["stop"][i]), components=True)
        reference_net = side * (ref_out - ref_in - funding) / ref_in * 10_000
        fills_net = side * (exit_ - entry - funding) / entry * 10_000
        for amount, expected, why in (
            (fixed + outcomes.COST, reference_net, "fixed price and funding basis"),
            (stock["costs_bps"]["fees"], (entry * fee_in + exit_ * fee_out) / entry * 10_000, "per-leg fees"),
            (stock["costs_bps"]["spread"] + stock["costs_bps"]["slippage"], reference_net - fills_net,
             "size-matched execution costs"),
        ):
            require(math.isclose(amount, expected, rel_tol=0, abs_tol=1e-8),
                    f"{inst} stock seed cannot represent dated {why} at {decision}")
        active.append(i)
        exact.append(net)
    require(active, "no rows for the frozen strategy choices")
    require(np.array_equal(fit_history.price(part, np.asarray(active, dtype=np.intp), calibration),
                           np.asarray(exact, dtype=np.float32)),
            f"{inst} dated net differs at the Training label precision")


def incumbent(home, snapshot, bound, opening):
    state = snapshot["state"]
    require(stamp(snapshot["as_of_ms"], "incumbent snapshot") == bound == opening - 1
            and state in ("empty", "named"), "an incumbent snapshot at the opening boundary is required")
    if state == "empty":
        require(set(snapshot) == {"as_of_ms", "state"}, "empty incumbent snapshot contains conflicting data")
        return {"as_of_ms": bound, "named": {}}
    out = {k: snapshot[k] for k in ("as_of_ms", "named", "selected_ms", "available_ms", "pins")}
    require(bool(out["named"]) and 0 < stamp(out["selected_ms"], "incumbent selection")
            <= stamp(out["available_ms"], "incumbent availability") <= bound, "named incumbent was unavailable at opening")
    require(paired_preparation.digest_pins(out["pins"], ("report", "policy", "exits")),
            "named incumbent artifact pins are missing")
    for kind, pin in out["pins"].items():
        pinned(home, f"incumbent-{kind}.json", pin)
    return out


def build(home, anchor, check=lambda: None, *, comparison=False):
    """Return candidate bytes and the matching step 15 preparation digest."""
    from engine.decisions import strategy_selector
    from engine.demo import fill_sim
    from engine.learning import outcomes
    from engine.strategies.compass_signals import VERSION

    try:
        # Keep the caller's path lexical. Resolve would follow unreviewed junctions before checking them.
        home = Path(home)
        require(home.is_absolute() and ".." not in home.parts, "use an absolute, isolated evidence directory")
        for directory in (*reversed(home.parents), home):
            plain(directory, directory=True)
        windows = compass_windows.approved_paired()
        start = holdout._ms(outcomes.START)
        deadline = compass_windows.learning_end(windows)
        opening = windows["evaluation"][0]
        docs, pins = documents(home, anchor, deadline, opening, comparison=comparison)
        plan = docs["plan"]
        require(plan["windows"] == windows and paired_exam.SHA.fullmatch(plan["code"])
                and isinstance(plan["strategies"], dict) and plan["strategies"], "plan differs from the frozen calendar or code selection")
        history, basis, lifetimes = partitions(plan, docs["listings"], docs["lineage"], start, deadline, pins)
        baseline = {action["strategy"]: action["settings_id"] for action in
                    strategy_selector.round_actions(paired_preparation.baseline_registry(plan["strategies"]))}
        cost_evidence = docs["costs"]
        calibration = cost_evidence["calibration"]
        cost_bound = pins["costs"][1]
        measurements = cost_evidence["measurements"]
        require(set(measurements) == {"books", "fills", "stops"}, "calibration lacks measured books, fills or stops")
        measured_at = []
        for kind, (source, observed) in measurements.items():
            require(paired_exam.SHA.fullmatch(source) and start <= stamp(observed, kind) <= cost_bound,
                    f"calibration has unpinned or late {kind}")
            measured_at.append(observed)
        used = {fill_sim.base(coin) for coin, months in history["coins"].items() if any(months.values())}
        require(fill_sim.measured(calibration, used), "stock calibration contains assumed or missing costs")
        schedules = fee_schedule(cost_evidence, cost_bound)
        funding = docs["funding"]
        require(set(funding["coverage"]) == set(funding["instruments"]), "funding coverage lacks instrument schedules")
        require(all(stamp(post[0], "funding publication") <= pins["funding"][1]
                    for inst in funding["instruments"].values() for post in inst["posts"]), "late funding publication")
        ledger = paired_exam.Funding(funding, [start, deadline], pins["plan"][0])
        if comparison:
            binding = {"paired_mode": comparison_costs.MODE}
        else:
            cap = docs["position-limit"]
            require(cap["as_of_ms"] == pins["position-limit"][1] == opening - 1
                    and stamp(cap["available_ms"], "cap availability") <= pins["position-limit"][1],
                    "no dated position limit at opening")
            best = incumbent(home, docs["incumbent"], pins["incumbent"][1], opening)
            binding = {"incumbent": best, "cap": {k: cap[k] for k in ("limit", "source", "available_ms")}}

        for name, fact in sorted(basis.items()):
            check()
            try:
                part = fit_history.read(staged(home, name), fact["sha256"])
                match = paired_preparation.PART.fullmatch(name)
                require(part["coin"].item() == match[1], "history symbol differs from the listed coin")
                proof = pinned(home, name.replace(".bin", ".closes.json"), docs["lineage"]["parts"][name]["closes_sha256"])
                require(proof["part_sha256"] == fact["sha256"], "close witness binds a different history part")
                close_labels(name, part, proof, lifetimes[name], schedules, ledger, funding["coverage"],
                             calibration, baseline, fact["last_observed_ms"], deadline)
            except paired_preparation.INPUT_ERRORS as error:
                raise Gap(f"{name}: {error}") from error

        recipe, exits = plan["signal_recipe"], plan["exit_recipes"]
        require(recipe["entry_contract"] == VERSION and isinstance(exits, dict),
                "plan lacks the sanitized frozen signal and exit recipes")
        sources = {
            "plan": pins["plan"][0], "listings": pins["listings"][0], "metrics": pins["lineage"][0],
            "settled_outcomes": manifest.digest([pins["lineage"][0], pins["funding"][0]]),
            "costs": pins["costs"][0], "teaching": manifest.digest([anchor, teaching.ONE_IN, teaching.FEWEST]),
        }
        if not comparison:
            sources.update(incumbent=pins["incumbent"][0], position_limit=pins["position-limit"][0])
        candidate = {"schema": 1, "code": plan["code"], "strategies_sha256": manifest.digest(plan["strategies"]),
                     "windows": windows, "signal_recipe": recipe, "fit_recipe": fit_history.RECIPE,
                     "history": {**history, "recipe": recipe, "half_life_days": fit_history.RECIPE["half_life_days"]},
                     "part_sources": basis, "sources": sources, **binding,
                     "calibration": calibration, "costs_observed_ms": max(measured_at)}
        raw = json_bytes(candidate)
        material, *_ = paired_preparation.preparation_contents(
            home, raw, plan["code"], plan["strategies"], check, frozen_recipes=(recipe, exits), mode=binding.get("paired_mode"))
        found = len(material["teaching_parts"])
        require(found >= teaching.FEWEST, f"only {found} verified teaching parts, need {teaching.FEWEST}")
        return raw, manifest.digest(material)
    except paired_preparation.INPUT_ERRORS as error:
        raise compass_windows.Deferred(f"Paired preparation candidate: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--comparison", action="store_true", help="Build seed evidence for the two-account simulation.")
    args = parser.parse_args(argv)
    try:
        raw, digest = build(args.evidence, args.inventory_sha256, comparison=args.comparison)
    except compass_windows.Deferred as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Unsigned candidate SHA-256 {sha(raw)}", file=sys.stderr)
    print(f"Step 15 preparation digest {digest}", file=sys.stderr)
    sys.stdout.buffer.write(raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
