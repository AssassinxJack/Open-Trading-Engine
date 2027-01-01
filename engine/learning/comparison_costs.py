"""Frozen current costs for the two B437 simulated accounts."""
import hashlib
import json
import math
import re
from pathlib import Path


MODE = "b437_paired_cost_simulation"
PIN = "comparison_costs_sha256"
FILE = "comparison-costs.json"
SOURCE = "comparison_costs"
NOTICE = "Simulation using frozen current OKX fees and measured Demo execution costs. Promotion is barred."
SHA = re.compile(r"[a-f0-9]{64}")
SWAP = re.compile(r"[A-Z0-9]+-USDT-SWAP")


def is_simulation(receipt):
    """Recognize the round mode and the earlier snapshot-only reports."""
    paired = (receipt.get("exam") or {}).get("paired") or {}
    return (receipt.get("paired_mode") == MODE or PIN in (receipt.get("paired_source") or {})
            or paired.get("mode") == MODE or PIN in (paired.get("source") or {}))


class CostGap(ValueError):
    """The approved cost evidence does not establish a simulation input."""


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def measured(row, as_of):
    from engine.demo.fill_sim import REAL_LEAST

    start, stop = row["observed_ms"]
    low, high = row["notional_usd"]
    return (type(start) is int and type(stop) is int and 0 < start <= stop <= as_of
            and all(finite(x) for x in (low, high, row["bps"])) and 0 < low <= high
            and 0 <= row["bps"] < 10_000 and type(row["n"]) is int and row["n"] >= REAL_LEAST
            and row["basis"] in ("demo_fills", "okx_fills_used_by_demo")
            and SHA.fullmatch(str(row["source_sha256"])))


class Snapshot:
    def __init__(self, ledger):
        """Validate the approved, redacted per-swap ledger before any account can use it."""
        try:
            self.as_of_ms = ledger["as_of_ms"]
            fee_class = ledger["fee_class"]
            self.rows = ledger["instruments"]
            self.gaps = ledger["gaps"]
            if (ledger["schema"] != 1 or ledger["purpose"] != MODE or ledger["venue"] != "OKX"
                    or type(self.as_of_ms) is not int or self.as_of_ms <= 0
                    or not all(isinstance(fee_class[k], str) and fee_class[k].strip() for k in ("entity", "tier"))
                    or not SHA.fullmatch(str(fee_class["source_sha256"]))
                    or not isinstance(self.rows, dict) or not isinstance(self.gaps, dict)
                    or not (self.rows or self.gaps) or self.rows.keys() & self.gaps.keys()):
                raise CostGap("Invalid comparison cost snapshot header or coverage ledger")
            for inst, why in self.gaps.items():
                if not SWAP.fullmatch(inst) or not isinstance(why, str) or not why.strip():
                    raise CostGap(f"{inst} has an invalid comparison cost gap")
        except (KeyError, TypeError, AttributeError) as error:
            raise CostGap(f"Malformed comparison cost snapshot header: {error}") from error
        for inst, row in self.rows.items():
            try:
                fee = row["fee"]
                since, seen = fee["effective_from_ms"], fee["observed_ms"]
                if (not SWAP.fullmatch(inst) or not isinstance(fee["group"], str) or not fee["group"].strip()
                        or not finite(fee["taker_bps"]) or not 0 <= fee["taker_bps"] < 10_000
                        or type(since) is not int or type(seen) is not int or not 0 < since <= seen <= self.as_of_ms
                        or not SHA.fullmatch(str(fee["source_sha256"]))):
                    raise CostGap(f"{inst} lacks a verified current OKX taker rate")
                for side in ("long", "short"):
                    for kind in ("market_entry", "stop"):
                        if not measured(row[side][kind], self.as_of_ms):
                            raise CostGap(f"{inst} {side} {kind} lacks direct measured Demo cost evidence")
            except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
                raise CostGap(f"{inst} has malformed or missing comparison cost evidence: {error}") from error

    def require(self, inst):
        if inst not in self.rows:
            raise CostGap(f"{inst} comparison costs unavailable: {self.gaps.get(inst, 'no verified per-swap row')}")
        return self.rows[inst]

    def fee(self, inst):
        return self.require(inst)["fee"]["taker_bps"] / 10_000

    def execution(self, inst, side, kind, notional=None):
        measured = self.require(inst)[side][kind]
        if notional is not None:
            low, high = measured["notional_usd"]
            if not low <= notional <= high:
                raise CostGap(f"{inst} {side} {kind} ${notional:.2f} outside measured ${low:.2f}–${high:.2f}")
        return measured["bps"]


def canonical(ledger):
    return json.dumps(ledger, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def encode(ledger):
    """Produce identical snapshot bytes from the same independently reviewed aggregate ledger."""
    Snapshot(ledger)
    return canonical(ledger)


def load(home: Path, sha):
    if not SHA.fullmatch(str(sha)):
        raise CostGap("Missing verified comparison cost snapshot pin")
    raw = (home / FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise CostGap(f"{FILE} changed from its verified bytes")
    ledger = json.loads(raw)
    if raw != canonical(ledger):
        raise CostGap(f"{FILE} differs from its canonical ledger bytes")
    return Snapshot(ledger)
