"""The grid's bookkeeping, used by the paper lab (tools/paper_lab.py). Pretend money only: nothing here talks to OKX.

The grid: lines step_pct apart, half of them above and half below the price at the start. Each gap between two lines
is one slot of money/slots dollars: bought on its lower line, sold on its upper line, again and again. At the start
the slots above the price are bought at once (half the money is then in the coin); the slots below wait for the price
to come down. No shorting, no stop-loss.
A fill is booked at the line itself, as a resting order would get, and pays the fee on the way in and on the way out.
Outside the lines nothing trades: above them everything is sold, below them everything is held at a loss.
"""
from __future__ import annotations

import json
import logging
import time

from state import atomic_write

FEE = 0.0005   # per side: the rate the bot assumes for a market order on futures


def now_ms():
    return int(time.time() * 1000)


def new_grid(inst, price, money, step_pct, slots, fee=FEE):
    half = slots // 2
    g = {"inst": inst, "start_px": price, "start_ms": now_ms(), "money": money, "fee": fee,
         "lines": [price * (1 + step_pct / 100) ** k for k in range(-half, slots - half + 1)],
         "slot_usd": money / slots, "cash": money, "held": [0.0] * slots, "opened": [0] * slots,
         "profit": 0.0, "fees": 0.0, "buys": 0, "sells": 0}
    for i in range(half, slots):   # the slots above the price: bought now, at the price of this moment
        _buy(g, i, price)
    return g


def _buy(g, i, px):
    """Slot i spends its dollars at px, the fee included."""
    usd = g["slot_usd"]
    g["held"][i] = usd * (1 - g["fee"]) / px
    g["opened"][i] = now_ms()
    g["cash"] -= usd
    g["fees"] += usd * g["fee"]
    g["buys"] += 1
    return {"side": "buy", "slot": i, "px": px, "qty": g["held"][i], "usd": usd}


def entry_px(g, i):
    return g["slot_usd"] * (1 - g["fee"]) / g["held"][i]   # what the slot paid per coin


def _sell(g, i, px):
    qty, gross = g["held"][i], g["held"][i] * px
    got = gross * (1 - g["fee"])
    t = {"side": "sell", "slot": i, "px": px, "qty": qty, "usd": got, "profit": got - g["slot_usd"],
         "entry_px": entry_px(g, i), "opened_ms": g["opened"][i]}
    g["held"][i] = 0.0
    g["cash"] += got
    g["fees"] += gross * g["fee"]
    g["profit"] += t["profit"]
    g["sells"] += 1
    return t


def step(g, price):
    """Book every fill this price brings, each at its own line; returns the trades."""
    trades = []
    for i, held in enumerate(g["held"]):
        low, high = g["lines"][i], g["lines"][i + 1]
        if not held and price <= low:
            trades.append(_buy(g, i, low))
        elif held and price >= high:
            trades.append(_sell(g, i, high))
    return trades


def worth(g, price):
    return g["cash"] + sum(g["held"]) * price


def save(obj, path):
    try:
        atomic_write(path, json.dumps(obj), tries=5)
    except PermissionError:
        logging.getLogger(__name__).warning("Could not replace Demo projection %s. Keeping its previous copy.", path)
