"""Entry settings for tuning existing replay strategies."""

from dataclasses import dataclass
import math
from types import MappingProxyType

from engine.strategies import new_rules
from tools import rule_test

M1 = 60_000
FIXED_EXIT = "atr_1u"
NATIVE_EXIT = "b277_native"
NATIVE_EXITS = frozenset((*rule_test.tm.bt.b275_strategies.NAMES, *new_rules.TRADED))   # the strategies with an exit of their own
DEFAULTS = (("min_range_bps", 0), ("max_range_bps", None), ("min_dollar_volume", 0))
RANGES = (("min_range_bps", (5, 12)), ("max_range_bps", (20, 40)),
          ("min_dollar_volume", (1_000, 10_000)))
# bounce only after forced selling, one more entry filter for the winners list: open interest fell by at least this share in an hour.
# Not in DEFAULTS, so every settings_id stays. 2: the strictest of 5, 4, 3 and 2 with 400 signals or more in both periods, chosen on counts alone.
OI_FALL, OI_FALLS = "min_oi_fall_1h_pct", {"bounce": 2}


@dataclass(frozen=True)
class Strategy:
    name: str
    exits: tuple = (FIXED_EXIT, "atr_15m")
    reference: str = FIXED_EXIT
    defaults: tuple = DEFAULTS
    ranges: tuple = RANGES
    needs: tuple = ("completed 1m candles", "native replay signals", "priced exit outcomes")

    def options(self):
        for key, values in self.ranges:
            for value in values:
                yield {"strategy": self.name, "parameters": {**dict(self.defaults), key: value}, "exit": self.reference}
        for exit_name in self.exits:
            if exit_name != self.reference:
                yield {"strategy": self.name, "parameters": dict(self.defaults), "exit": exit_name}

    def baseline(self):
        return {"strategy": self.name, "parameters": dict(self.defaults), "exit": self.reference}


REGISTRY = MappingProxyType({
    name: Strategy(
        name, exits=(NATIVE_EXIT,) if name in NATIVE_EXITS else (FIXED_EXIT, "atr_15m"),
        reference=NATIVE_EXIT if name in NATIVE_EXITS else FIXED_EXIT,
        needs=Strategy.needs + (("funding", "open interest") if name == "funding_div" else
                                ("weekly rank membership",) if name == "cmom" else ()),
    )
    for name in rule_test.STRATEGIES
} | {   # every setting of the rule is an exit of its own; the entry filters say nothing about trades of days
    name: Strategy(name, exits=new_rules.exits(name), reference=new_rules.OWN_EXIT, ranges=(),
                   needs=("whole hours of up to 495 days", "own stop and exit"))
    for name in new_rules.TRADED
})


def native(exit_id):
    return exit_id == NATIVE_EXIT or new_rules.own(exit_id)


def fits(strategy, exits):
    """Are these exits the strategy's own kind? The four hourly strategies have one, each new strategy its settings, the others none."""
    exits = set(exits)
    if strategy in new_rules.TRADED:
        return exits <= set(REGISTRY[strategy].exits)
    return exits == {NATIVE_EXIT} if strategy in NATIVE_EXITS else not any(map(native, exits))


def storage_exit(exit_name):
    """B277 plans and exits natively. The existing outcome publisher stores that trade under atr_1u."""
    return FIXED_EXIT if native(exit_name) else exit_name


def accepts(parameters, range_bps, dollar_volume, oi_1h_pct=math.nan):
    """Apply one frozen entry overlay to a native signal using only closed candles and the open interest already published."""
    if (fall := parameters.get(OI_FALL)) is not None and (
            oi_1h_pct is None or not math.isfinite(oi_1h_pct) or round(oi_1h_pct, 4) > -fall):   # rounded: saved rows hold it as float32
        return False
    minimum, maximum, volume = (parameters[k] for k, _ in DEFAULTS)
    if (minimum, maximum, volume) == (0, None, 0):
        return True
    if any(v is None or not math.isfinite(v) for v in (range_bps, dollar_volume)):
        return False
    range_bps, dollar_volume = round(range_bps, 8), round(dollar_volume, 4)
    return range_bps >= minimum and (maximum is None or range_bps <= maximum) and dollar_volume >= volume


def market_features(candles):
    """The last hour's mean minute range in bps and mean quote-dollar volume, as in fill_sim.Costs.at."""
    bars = candles[-60:]
    if len(bars) != 60 or any(
        b["ts"] != bars[0]["ts"] + i * M1 or str(b.get("confirm", "1")) != "1" or b["c"] <= 0
        for i, b in enumerate(bars)
    ):
        return math.nan, math.nan
    return average_features([(b["h"] - b["l"]) / b["c"] * 1e4 for b in bars],
                            [b["vol"] * b["c"] for b in bars])


def average_features(ranges, volumes):
    return sum(ranges) / 60, sum(volumes) / 60
