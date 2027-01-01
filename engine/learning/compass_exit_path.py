"""Bind independently captured Demo evidence to the offline exit optimizer."""
from decimal import Decimal
from math import isclose, isfinite, nextafter

from engine.learning.compass_exit_opt import (
    Entry, ExitRules, Fill, Mark, NativeDemoCostsV1, OrdinaryDemoProtection, Sample, _control_fill, _tick,
)


def build_sample(trade, *, quotes, tick_size, regime, regime_available_ms, available_ms,
                 funding_events, stop_slippage_bps, complete, forced_exit=None, hour_checks=None,
                 hour_through_ms=None, evidence_through_ms=None):
    """Return (Sample, None) or (None, abstention reason).

    Supply the unrounded native close and all management observations through the
    first deadline check or independent EMA cross, even after the control closes.
    For untimed plans, evidence_through_ms identifies the final witnessed
    observation. It records coverage only.
    Each quote is (management_ms, ticker_ms, (last, bid, ask)). Complete attests
    to uninterrupted native management and settled funding coverage for that
    whole interval, including absence of other native exits and applicability of
    the supplied stop slippage throughout. Funding is signed position cash
    keyed by settlement ms. Quote management uses last, while the separate EMA
    execution uses its side of the book. Each row represents one observation.
    Hourly B277 witnesses keep accounting time separate from scanner
    observation time. An hourly execution is separate from the quote rows.
    An EMA event is (fill_ms, "ema_cross", executable_price), captured
    from the signal independently of the trade. Availability includes the
    quotes, event, settled funding and independent close. Capture owns these
    attestations. No chronology is inferred from trade fields or candles.
    """
    try:
        if complete is not True:
            raise ValueError("incomplete Demo quote or funding coverage")
        ordinary = "round_exit_plan" in trade
        if (any(trade.get(key) for key in ("milk", "mirror", "twin", "basket", "be_done"))
                or (ordinary and (trade.get("b277") or "round_native_plan" in trade))
                or (not ordinary and (not trade.get("b277") or trade.get("base_risk")))):
            raise ValueError("unsupported Demo protection")
        plan = trade["round_exit_plan" if ordinary else "round_native_plan"]
        opened, deadline = trade["opened_ms"], plan["deadline_ms"]
        price, notional = trade["entry"], trade["notional"]
        side = {"long": 1, "short": -1}[trade["side"]]
        if not isfinite(tick_size) or tick_size <= 0:
            raise ValueError("invalid tick size")
        tick = Decimal(str(tick_size))

        def on_tick(value):
            return isfinite(value) and value > 0 and not Decimal(str(value)) % tick

        stop, target = plan["stop"], plan["tp"]
        protection = None
        trail = breakeven = None
        distance = None if target is None else side * (target - price) / price * 10_000
        if ordinary:
            from engine.risk.risk import stop_distances

            cfg, atr = trade["base_risk"], trade["base_atr"]
            hold = cfg.get("max_hold_minutes")
            expected_deadline = opened + hold * 60_000 if hold else None
            if (not isinstance(cfg, dict) or str(cfg.get("stop_mode")).lower() != "atr"
                    or not isfinite(atr) or atr <= 0 or trade["best"] != price
                    or trade["be_done"] is not False or not isfinite(trade["be"])
                    or not plan["recipe_sha256"] or deadline != expected_deadline
                    or (target is not None and (not isfinite(target) or target <= 0))):
                raise ValueError("unsupported ordinary Demo ATR protection")
            distances = stop_distances(price, price, cfg, atr)
            trail = distances["trail"] / price * 10_000
            breakeven = distances["be"] / price * 10_000 or None
            protection = OrdinaryDemoProtection(cfg.copy(), atr, target, trade["best"])
        else:
            if not on_tick(stop) or (target is not None and not on_tick(target)):
                raise ValueError("off-tick native protection")
            if distance is not None:
                # Keep the encoded target from rounding outward by one tick.
                distance = nextafter(distance, 0)
                replay_target = Decimal(str(price)) * (10_000 + side * Decimal(str(distance))) / 10_000
                if _tick(replay_target, tick_size, up=side == 1) != target:
                    raise ValueError("native target cannot be encoded")
        if (any(type(ms) is not int for ms in (opened, regime_available_ms, available_ms))
                or (deadline is not None and type(deadline) is not int)
                or (deadline is None and not ordinary)
                or not isinstance(regime, str) or not isinstance(trade["ref"], str)):
            raise ValueError("invalid entry identity or timestamps")
        entry = Entry(trade["ref"], trade["strategy"], regime, regime_available_ms,
                      opened, price, side, tick_size, stop, deadline,
                      ExitRules(trail, breakeven, distance), 0, 0, 0,
                      NativeDemoCostsV1(trade["qty"], notional, trade["fee_in"],
                                        trade["fee_out"], stop_slippage_bps), protection)
        native = {
            ("quote", "stop"): "stop",
            ("quote", "take profit"): "target",
            ("quote", "time limit"): "timeout",
            ("opposite_signal", "ema_cross"): "forced",
            ("opposite_signal_quote_v1", "ema_cross"): "forced",
        }.get((trade["exit_source"], trade["why"]))
        if ordinary and trade["exit_source"] == "quote" and trade["why"] in ("milk stop", "stop at entry"):
            native = "stop"
        hourly = None
        if hour_checks is not None:
            from engine.learning.compass_native_path import bind_hour_path

            if ordinary or forced_exit is not None:
                raise ValueError("conflicting forced exit evidence")
            hourly, error = bind_hour_path(trade, checks=hour_checks,
                                           through_ms=hour_through_ms, available_ms=available_ms)
            if error is not None:
                raise ValueError(error)
            if hourly and trade["why"] == hourly["why"]:
                native = "forced"
        if native is None:
            raise ValueError("unsupported native close source")
        if forced_exit is not None:
            forced_ms, event, event_price = forced_exit
            if (event != "ema_cross" or trade["strategy"] not in ("ema", "ema5")
                    or type(forced_ms) is not int or not opened < forced_ms
                    or (deadline is not None and forced_ms >= deadline)):
                raise ValueError("unsupported native forced event")
        if native == "forced" and forced_exit is None and hourly is None:
            raise ValueError("missing independent EMA event")
        settlements = sorted((int(ms), cash) for ms, cash in funding_events.items())
        if (len({ms for ms, _ in settlements}) != len(settlements)
                or any(ms <= opened or not isfinite(cash) for ms, cash in settlements)):
            raise ValueError("invalid funding settlements")

        marks = []
        previous, previous_stamp, funding_index = opened, opened, 0
        for managed, stamp, (last, bid, ask) in quotes:
            if marks and (marks[-1].force_exit or (deadline is not None and previous >= deadline)):
                raise ValueError("quotes extend beyond terminal observation")
            if (type(managed) is not int or type(stamp) is not int
                    or not previous < managed <= available_ms or managed - previous > 90_000
                    or not previous_stamp <= stamp <= managed or managed - stamp > 10_000
                    or not 0 < bid <= ask or not isfinite(ask)):
                raise ValueError("unordered, stale or gapped Demo quotes")
            if hourly is not None and managed >= hourly["observed_ms"]:
                raise ValueError("ambiguous ordering of quote and hourly Demo exit")
            if not on_tick(last):
                raise ValueError("invalid native ticker last")
            forced = forced_exit is not None and managed == forced_ms
            price = (bid if side == 1 else ask) if forced else last
            if forced_exit is not None and (managed > forced_ms or (
                    forced and (not on_tick(price) or price != event_price))):
                raise ValueError("EMA cross lacks matching executable quote")
            if forced and native == "forced":
                trigger = trade["trigger_ms"]
                if trade["exit_source"] == "opposite_signal_quote_v1":
                    check = trade["round_cross_check"]
                    if check["trigger_ms"] != trigger or not opened < trigger <= check["observed_ms"] <= stamp:
                        raise ValueError("EMA quote predates confirmed native signal")
                elif price != last or not opened < trigger <= stamp:
                    raise ValueError("legacy EMA close lacks matching quote evidence")
            cash = 0.0
            while funding_index < len(settlements) and settlements[funding_index][0] <= managed:
                cash += settlements[funding_index][1]
                funding_index += 1
            marks.append(Mark(managed, price, force_exit=forced, funding_cash=cash))
            previous, previous_stamp = managed, stamp

        if hourly is not None:
            observed, recorded = hourly["observed_ms"], hourly["recorded_ms"]
            if observed - previous > 90_000:
                raise ValueError("gap before hourly Demo exit")
            # Replace funding accumulated to the previous quote with the ledger
            # amount at Demo's accounting timestamp. The event itself is causal.
            funding = sum(cash for ms, cash in settlements if ms <= recorded)
            marks.append(Mark(observed, hourly["price"], force_exit=True,
                              funding_cash=funding - sum(mark.funding_cash for mark in marks),
                              accounting_ms=recorded))
        if hour_checks is not None and (not marks or marks[-1].ms != hour_through_ms):
            raise ValueError("hourly scanner and quote coverage disagree")
        if forced_exit is not None and (not marks or not marks[-1].force_exit):
            raise ValueError("missing terminal EMA quote")
        fill_ms = trade["fill_ms"]
        if not opened < fill_ms <= available_ms or trade["processed_ms"] > available_ms:
            raise ValueError("independent control unavailable")
        accounting_ms = None
        if hourly is not None and trade["why"] == hourly["why"]:
            accounting_ms, fill_ms = fill_ms, hourly["observed_ms"]
        original = Fill(fill_ms, trade["exit"], native, trade["net"] / notional * 10_000,
                        stop_detail=trade["why"] if ordinary and native == "stop" else None,
                        accounting_ms=accounting_ms)
        sample = Sample(entry, tuple(marks), original, available_ms, evidence_through_ms)
        control = _control_fill(sample)
        if control.reason != native or not isclose(control.net_bps, original.net_bps, rel_tol=0, abs_tol=1e-8):
            raise ValueError("native close reason or net parity failed")
        return sample, None
    except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as error:
        return None, str(error)
