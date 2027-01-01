"""Independent coverage for each Compass outcome publication."""

import re

RECEIPT = "outcome-plan.json"
UNIT = re.compile(r"(outcome_store/[A-Z0-9]+/[A-Za-z0-9_]+/\d{4}-\d{2}_\d+)_[a-f0-9]{20}\.csv\.gz")


def round_exits():
    """The stored exits a round reads: the strategies' own, and the two arms of the target exit experiment.
    shortcut: none of them is an outcomes.FULL exit (made over all history), when one is, plan_months must count its months."""
    from engine.learning import exit_evidence, outcomes, strategy_registry

    read = {strategy_registry.storage_exit(name) for spec in strategy_registry.REGISTRY.values() for name in spec.exits}
    return [name for name, _, _ in outcomes.variants() if name in read | {exit_evidence.CONTROL, exit_evidence.ALTERNATE}]


def plan_months(root, ranking, *, klines=None):
    """Plan the producer's logical partitions from archive metadata and the exits the round reads."""
    from engine.learning import outcomes

    folder = root / "data" / "klines" if klines is None else klines
    variants = {name: outcomes.slug(name) for name in round_exits()}
    if not variants or len(set(variants.values())) != len(variants):
        raise ValueError("invalid Compass outcome plan exit variants")

    partitions = {}
    for coin in ranking["coins"]:
        whole = {outcomes.holdout._day(start)[:7] for start, path in outcomes.bc.files(folder, coin, "1m")
                 if path.name.endswith(f"-{outcomes.holdout._day(start)[:7]}.zip") and path.is_file()}
        partitions[coin] = [unit for lo, hi in outcomes.tm.year_spans(folder, coin, outcomes.bc.month_ms(outcomes.START))
                            for unit in outcomes.rs.units(lo, hi) if unit[0] in whole]

    plans = {}
    for month, cohort in ranking["months"].items():
        expected = []
        for coin in cohort["coins"]:
            units = partitions[coin]
            if not any(unit[0] == month for unit in units):
                raise RuntimeError(f"Compass outcome plan has no complete partition for {coin} in {month}")
            expected.extend(f"{outcomes.HOME}/{coin}/{slug}/{unit_month}_{start}"
                            for unit_month, start, _ in units if unit_month == month for slug in variants.values())
        if not expected:
            raise RuntimeError(f"Compass outcome plan has no ranked coins for {month}")
        plans[month] = sorted(expected)
    if not plans:
        raise RuntimeError("Compass outcome plan has no historical months")
    return plans


def require_coverage(month, expected, units):
    """Require one published generation for every planned coin, variant and partition start."""
    actual = set()
    for name in units:
        match = UNIT.fullmatch(name)
        if match is None or match[1] in actual:
            raise RuntimeError(f"Compass outcome plan for {month} has an invalid or duplicate partition: {name}")
        actual.add(match[1])
    required = set(expected)
    if not required or actual != required:
        raise RuntimeError(f"Compass outcome plan mismatch for {month} "
                           f"({len(required - actual)} missing, {len(actual - required)} unexpected partitions)")
