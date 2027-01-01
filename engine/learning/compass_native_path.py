"""Bind independently witnessed B277 hourly Demo decisions to their control."""
from math import isfinite

from engine.strategies.b275_strategies import NAMES, bar_exit

HOUR = 3_600_000
MINUTE = 60_000
REASONS = {
    "squeeze": {"momentum flip", "momentum fade"},
    "funding_div": {"opposite signal"},
    "meanrev_trend": {"midline", "trend flip"},
    "mtf_momentum": {"opposite cross", "daily flip"},
}
QUOTE_REASONS = {"stop", "take profit", "time limit"}


def hour_check(entry, *, hours, days, extra, cutoff_ms, native_processed_ms, observed_ms):
    """Call at Demo's hour_ready hook, including for independently tracked holds."""
    strategy, side = entry["strategy"], entry["side"]
    if strategy not in NAMES or side not in ("long", "short") or entry.get("b277") is not True:
        raise ValueError("unsupported B277 position")
    if any(type(ms) is not int for ms in (cutoff_ms, native_processed_ms, observed_ms)):
        raise ValueError("invalid B277 scanner clocks")
    boundary = cutoff_ms // HOUR * HOUR
    hours = [bar for bar in hours if str(bar.get("confirm", "1")) == "1"]
    days = [bar for bar in days if str(bar.get("confirm", "1")) == "1"]
    if (not hours or int(hours[-1]["ts"]) + HOUR != boundary
            or not entry["opened_ms"] < boundary <= cutoff_ms <= native_processed_ms <= observed_ms < boundary + HOUR):
        raise ValueError("invalid B277 scanner boundary")
    price = float(hours[-1]["c"])
    if not isfinite(price) or price <= 0:
        raise ValueError("invalid B277 accounting price")
    return {"ref": entry["ref"], "boundary_ms": boundary, "native_processed_ms": native_processed_ms,
            "observed_ms": observed_ms,
            "why": bar_exit(strategy, side, hours, days, extra), "price": price}


def bind_hour_path(trade, *, checks, through_ms, available_ms):
    """Return (forced event or None, abstention reason or None).

    Capture attests that through_ms is the first terminal management observation
    and that checks come from the same scanner inputs for this tracked entry.
    Quote ordering, fill parity and funding coverage still require validation by
    the sample builder. The returned price is the historical Demo accounting
    fill, and observed_ms is the earliest replay order at which it may apply.
    """
    try:
        strategy, opened = trade["strategy"], trade["opened_ms"]
        deadline = trade["round_native_plan"]["deadline_ms"]
        fill, processed = trade["fill_ms"], trade["processed_ms"]
        if (strategy not in REASONS or trade.get("b277") is not True
                or trade["exit_source"] != "quote"
                or any(type(ms) is not int for ms in (opened, deadline, fill, processed,
                                                     through_ms, available_ms))
                or not opened < deadline or not opened < fill <= processed <= through_ms <= available_ms):
            raise ValueError("unsupported B277 control or coverage")

        boundary = (opened // HOUR + 1) * HOUR
        previous = opened
        event = None
        for row in checks:
            observed, why, price = row["observed_ms"], row["why"], row["price"]
            native_processed = row["native_processed_ms"]
            if (event is not None or row["ref"] != trade["ref"]
                    or type(row["boundary_ms"]) is not int or row["boundary_ms"] != boundary
                    or type(observed) is not int or not previous < observed <= available_ms
                    or type(native_processed) is not int
                    or not boundary <= native_processed <= observed < boundary + HOUR
                    or not isfinite(price) or price <= 0
                    or (why is not None and why not in REASONS[strategy])):
                raise ValueError("invalid or discontinuous B277 hourly evidence")
            if observed > through_ms:
                # Only the terminal hour may corroborate coverage after the timeout.
                if not (deadline <= through_ms < native_processed
                        and boundary <= through_ms < boundary + HOUR):
                    raise ValueError("unproven ordering of B277 timeout and hourly witness")
            elif why is not None:
                recorded = boundary - MINUTE
                if not opened < recorded < observed or observed != through_ms:
                    raise ValueError("ambiguous B277 hourly terminal timing")
                event = {**row, "recorded_ms": recorded}
            previous = observed
            boundary += HOUR

        if event is None and (boundary <= through_ms or through_ms < deadline):
            raise ValueError("incomplete B277 hourly coverage")
        if trade["why"] in REASONS[strategy]:
            if (event is None or trade["why"] != event["why"] or trade["exit"] != event["price"]
                    or fill != event["recorded_ms"] or trade["trigger_ms"] != fill
                    or processed != event["native_processed_ms"]):
                raise ValueError("B277 hourly control differs from independent witness")
        elif trade["why"] not in QUOTE_REASONS or (event is not None and processed >= event["observed_ms"]):
            raise ValueError("unproven ordering of B277 control and hourly witness")
        return event, None
    except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as error:
        return None, str(error)
