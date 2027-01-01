"""Train a candidate that can recommend an earlier exit without changing the existing risk bounds.

    .venv\\Scripts\\python.exe tools\\inposition.py [--workers N]

What it does. Every trade of the BASE exit (cow_milker, a FULL variant of the B164a outcome store: its side, entry, how long
it held and what it netted are stored) is looked at again every CHECK_MIN minutes while the base exit is still ahead. At a
check only what was known then counts (the bars up to and including the last closed one): the return so far, the best and
worst price so far, the minutes held, the range and the last moves, and the strategy. The label is the gain of leaving NOW
(next bar's open, the replay's convention, the same fixed round-trip cost and flat funding as backtest._replay_exit) over
what the base exit made. A LightGBM model learns that gain on EARLIER months only (a fit row's trade has ended before the
validation slice starts: purged), the margin is picked on one validation month, and the policy is frozen with a hash and a
time. It acts only when the predicted gain of leaving beats the margin; else the base exit runs as before. A decision can
only end a trade EARLIER than the base exit (a stop pulled to the market); it never loosens a stop, and the base exit's own
hard stops and risk bounds still apply before and after each check. The policy abstains when no validation margin qualifies.
It is judged separately from B128's frozen-at-entry exits: its own lines in the B152 ledger (logs/training/experiments.jsonl),
the paired gain per trade over the base exit, on 7-day blocks. Lines for the months after the fit are retrospective (not
after the freeze) and cannot be credible; only trades after the policy's freeze make a post-freeze line.
A check needs consecutive 1-minute bars up to its fill (a gap in the candles gives none, so no
fill can fall after the base exit); a base exit that did not finish (outcomes.UNFINISHED) gives no check and no label; leaving
now pays the settlements the base trade pays (train_entry_model.paid_funding from the funding file), the flat rate only where
there is no file; the frozen model file is checked against its hash before it predicts.
A second baseline, report only (b128_baseline): when B128's frozen policy (models/adaptive_exit.json, tools/adaptive_exit.py
on branch b128v2) exists, the same trades under the exit it picks at entry, read from the outcome store, beside the base exit
and this challenger, on the fixed-cost net, with counts; it says so when its cells do not map cleanly and why when B128's
policy or code is not there. Only a policy B128 registered (models/frozen.json) and has not set aside counts; trades before its
freeze plus the embargo are hindsight (it learned on trades like them) and are reported apart from the trades after; the
report's receipt lists the variant files it read, and the skip signature covers them. It adds no ledger line. The round runs this tool as a step after the outcome table.
NOT built here (a separate, larger build): pulling the stop to a LEVEL without leaving, which needs the trade's path
re-simulated with the new stop through risk.simulate_exit. Also: leaving now is costed at the fixed round trip (no
calibrated cost for an unplanned exit), and B152 lets only the simulated cost row reject, so these lines can say
"inconclusive" or "above zero, not after a freeze", never "credible negative".
Writes logs/training/inposition.json and models/inposition/<hash>.json/.txt. No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np  # noqa: E402
from state import atomic_write  # noqa: E402
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import holdout  # noqa: E402
import outcomes as oc  # noqa: E402
import train_entry_model as tm  # noqa: E402

M1 = 60_000
BASE = "cow_milker"          # the exit the challenger sits on (a FULL variant: every month of the history is stored)
CHECK_MIN, CAP_MIN = 15, 360 # a check every 15 minutes, in the first 6 hours of a trade (backtest.HORIZONS[0])
COST, FUNDING = oc.COST, oc.FUNDING   # the replay's fixed round trip and flat funding per 8 h
FIT_MONTHS, VAL_MONTHS, TEST_MONTHS = 6, 1, 2
MARGINS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)   # bps of predicted gain the policy must see before it leaves
MIN_ACTS = 30                # a margin counts on the validation month only with this many exits
FIT_ROWS = 600_000           # at most this many fit rows (an even stride keeps the order)
TAIL_MS = (CAP_MIN + 120) * 60_000   # candles past a month's end: a trade that starts in its last hour still has its checks
FEATURES = ("minutes", "ret_bps", "mfe_bps", "mae_bps", "giveback_bps", "range_bps", "slope_bps", "strategy", "side")
PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": 7,
          "deterministic": True, "num_threads": 3, "verbose": -1}
ROUNDS, EARLY = 300, 30
HOME, STATUS = "inposition", "inposition.json"   # models/<HOME>/<hash>.json and .txt; logs/training/<STATUS>
TRADES = "inposition_trades.json"   # B178 F2: per frozen version, its leave/hold result on each trade after its freeze
COMPARED = f"base exit: {BASE}"
ENGINE = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]   # in every policy's hash


# ---------- one trade's checks: only what was known at each check ----------
def check_rows(ts, o, h, l, c, i0: int, d: int, hold_min: float, base_net: float, strategy: int,
               funding=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(features, gain, minutes) per check of one trade. ts, o, h, l, c: the coin's 1m candles (ts in ms, ascending); i0: the
    entry bar (the trade enters at its open); d: +1 long, -1 short; hold_min: how long the base exit held; base_net: what it
    netted; funding: the coin's settlements (extra_inputs.funding) or None.
    A check after m minutes decides on the bars i0 .. i0+m-1 (closed) and leaves at the open of bar i0+m, only while the base
    exit is still ahead (in TIME: m minutes is before its hold) and only when every step from the entry bar to the fill bar is
    exactly one minute (a gap, or a repeated minute, in the candles gives no check from there on, T7). gain = what leaving
    then nets minus base_net; its funding is the settlements paid, as the base trade's (tm.paid_funding), else the flat rate."""
    hold_ms = int(round(hold_min * M1))
    steps = np.diff(np.asarray(ts[i0:i0 + CAP_MIN + 1], dtype=np.int64))
    bad = np.flatnonzero(steps != M1)
    run = int(bad[0]) if len(bad) else len(steps)   # the leading steps that are each exactly one minute: every one counts, so
    ms = [m for m in range(CHECK_MIN, CAP_MIN + 1, CHECK_MIN)   # a repeated minute cannot hide a missing one
          if m * M1 < hold_ms and i0 + m < len(o) and m <= run]
    if not ms:
        return np.zeros((0, len(FEATURES)), dtype=np.float32), np.zeros(0), np.zeros(0)
    top = ms[-1]
    px0 = float(o[i0])
    hs, ls, cs = (np.asarray(a[i0:i0 + top], dtype=float) for a in (h, l, c))
    best = np.maximum.accumulate(hs) if d == 1 else np.minimum.accumulate(ls)
    worst = np.minimum.accumulate(ls) if d == 1 else np.maximum.accumulate(hs)
    spread = np.concatenate([[0.0], np.cumsum((hs - ls) / cs)])   # for the mean range of the last 30 bars
    rows, gains = [], []
    for m in ms:
        last = m - 1                                              # the last closed bar, relative to the entry bar
        ret = d * (cs[last] / px0 - 1) * 1e4
        mfe = max(0.0, d * (best[last] / px0 - 1) * 1e4)
        mae = max(0.0, d * (px0 - worst[last]) / px0 * 1e4)
        width = min(30, m)
        rng = (spread[m] - spread[m - width]) / width * 1e4
        back = min(5, last)
        slope = d * (cs[last] / cs[last - back] - 1) * 1e4 if back else 0.0
        rows.append((m, ret, mfe, mae, mfe - ret, rng, slope, strategy, d))
        paid = tm.paid_funding(funding, "long" if d == 1 else "short", int(ts[i0]), int(ts[i0 + m])) if funding is not None else None
        leave = d * (float(o[i0 + m]) / px0 - 1) * 1e4 - COST - (FUNDING * (m / 60) / 8 if paid is None else paid)
        gains.append(leave - base_net)
    return np.asarray(rows, dtype=np.float32), np.asarray(gains), np.asarray(ms, dtype=float)


# ---------- the trades and their candles ----------
def _home(root: Path) -> Path:
    return Path(root) / "logs" / "training" / oc.HOME


def usable_months(root: Path, now_ms: Optional[int] = None) -> List[int]:
    """The complete months (their first ms, oldest first) the base variant is stored for."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    cur = bc.month_ms(time.strftime("%Y-%m", time.gmtime(now / 1000)))
    train = _home(root).parent
    index = oc.unit_index(train)
    have = {bc.month_ms(f.name[:7]) for sym in oc.scope_coins(train, index)
            for f in oc.unit_files(train, _home(root) / sym / oc.slug(BASE), index)
            if not oc.partial(f)}
    out = []
    for lo in sorted(have):
        if lo < cur:
            out.append(lo)
    return out


def coin_month(job: tuple) -> Dict[str, np.ndarray]:
    """One coin's check rows of one month: arrays features, gain, minutes, trade (an id inside the month), entry_ms,
    exit_ms, base_net, hold_min. Left out: a trade whose entry bar is not in the candles and one whose base exit did not
    finish (outcomes.UNFINISHED: its net is no result, so no label could come of it)."""
    folder, home, sym, lo, hi, data, *only = job
    files = sorted((Path(home) / sym / oc.slug(BASE)).glob(f"{time.strftime('%Y-%m', time.gmtime(lo / 1000))}_*.csv.gz"))
    if only and only[0] is not None:   # the running month's published partial unit, never an unpublished one
        files = [f for f in files if f.name in only[0]]
    trades = oc.read_unit(files[-1]) if files else []
    cols = {k: [] for k in ("x", "gain", "minutes", "trade", "entry", "exit", "net", "hold")}
    if not trades:
        return {k: np.zeros(0) for k in cols} | {"x": np.zeros((0, len(FEATURES)), dtype=np.float32)}
    c1 = bc.load(Path(folder), sym, "1m", lo, hi + TAIL_MS)
    ts = np.asarray([b["ts"] for b in c1], dtype=np.int64)
    o, h, l, c = (np.asarray([b[k] for b in c1], dtype=float) for k in ("o", "h", "l", "c"))
    funding = xi.funding(Path(data), sym) if data else None   # the base trades' own funding source (outcomes.coin)
    at_hold = 5 + list(oc.bt.OUTCOME).index("hold_min")
    for k, r in enumerate(trades):
        strategy, d, ms, net, hold = r[0], int(r[1]), int(r[2]), float(r[3]), float(r[at_hold])
        i0 = int(np.searchsorted(ts, ms))
        if i0 >= len(ts) or ts[i0] != ms or hold <= CHECK_MIN or r[4] in oc.UNFINISHED:
            continue
        x, gain, minutes = check_rows(ts, o, h, l, c, i0, d, hold, net, oc.rt.STRATEGIES.index(strategy)
                                      if strategy in oc.rt.STRATEGIES else -1, funding)
        if not len(gain):
            continue
        cols["x"].append(x)
        cols["gain"].append(gain)
        cols["minutes"].append(minutes)
        cols["trade"].append(np.full(len(gain), k))
        cols["entry"].append(np.full(len(gain), ms, dtype=np.int64))
        cols["exit"].append(np.full(len(gain), ms + int(round(hold * 60_000)), dtype=np.int64))
        cols["net"].append(np.full(len(gain), net))
        cols["hold"].append(np.full(len(gain), hold))
    return {k: (np.concatenate(v) if v else (np.zeros((0, len(FEATURES)), dtype=np.float32) if k == "x" else np.zeros(0)))
            for k, v in cols.items()}


def dataset(root: Path, months: List[int], workers: int = 1, only=None) -> Dict[str, np.ndarray]:
    """Every coin's check rows of these months, in one set, ordered by entry time then trade then check; `trade` is made
    unique over the whole set. only: the unit file names allowed (B178: the running month's published partials)."""
    folder, home = Path(root) / "data" / "klines", _home(root)
    train = home.parent
    index = oc.unit_index(train)
    shown = oc.published(train) if only is not None else set()
    coins = oc.scope_coins(train, index, shown)
    jobs = []
    for sym in coins:
        names = only
        if index is not None:
            names = {path.name for path in oc.unit_files(train, home / sym / oc.slug(BASE), index, shown)
                     if only is None or path.name in only}
        jobs.extend((str(folder), str(home), sym, lo, holdout._ms(holdout._month(holdout._index(
            time.strftime("%Y-%m", time.gmtime(lo / 1000))) + 1)), str(Path(root) / "data"), names)
                    for lo in months)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            parts = list(pool.map(coin_month, jobs))
    else:
        parts = [coin_month(j) for j in jobs]
    out: Dict[str, List[np.ndarray]] = {k: [] for k in ("x", "gain", "minutes", "entry", "exit", "net", "hold", "trade", "coin")}
    base = 0
    for j, part in zip(jobs, parts):
        if not len(part["gain"]):
            continue
        for k in ("x", "gain", "minutes", "entry", "exit", "net", "hold"):
            out[k].append(part[k])
        out["trade"].append(part["trade"] + base)
        out["coin"].append(np.full(len(part["gain"]), coins.index(j[2])))
        base += int(part["trade"].max()) + 1
    cat = {k: (np.concatenate(v) if v else np.zeros((0, len(FEATURES)), dtype=np.float32) if k == "x" else np.zeros(0))
           for k, v in out.items()}
    order = np.lexsort((cat["minutes"], cat["trade"], cat["entry"])) if len(cat["gain"]) else np.zeros(0, dtype=int)
    return {k: v[order] for k, v in cat.items()}


# ---------- the policy: fit on earlier months, frozen ----------
def act(pred: np.ndarray, trade: np.ndarray, margin: float) -> np.ndarray:
    """Per row: True where the policy leaves, only at the FIRST check of its trade whose predicted gain beats the margin.
    Rows of one trade are in check order."""
    hit = np.flatnonzero(pred > margin)
    first = np.zeros(len(pred), dtype=bool)
    if len(hit):
        _t, at = np.unique(trade[hit], return_index=True)
        first[hit[at]] = True
    return first


def per_trade(data: Dict[str, np.ndarray], leave: np.ndarray) -> Dict[str, np.ndarray]:
    """One line per trade: when it entered, what the base exit made, what the challenger made (the base's own when no check
    left), and the minute it ended (the base's hold when none left)."""
    trade = data["trade"]
    if not len(trade):
        z = np.zeros(0)
        return {"entry": z.astype(np.int64), "base": z, "challenger": z, "minutes": z, "hold": z, "acted": z.astype(bool),
                "coin": z.astype(int), "strategy": z.astype(int)}
    keys, start = np.unique(trade, return_index=True)   # rows are grouped by trade
    base, hold, entry = data["net"][start], data["hold"][start], data["entry"][start]
    who = {"coin": data["coin"][start].astype(int) if "coin" in data else np.zeros(len(keys), dtype=int),
           "strategy": data["x"][start, FEATURES.index("strategy")].astype(int)}
    chal, minutes, acted = base.copy(), hold.copy(), np.zeros(len(keys), dtype=bool)
    rows = np.flatnonzero(leave)
    if len(rows):
        at = np.searchsorted(keys, trade[rows])
        chal[at] = base[at] + data["gain"][rows]
        minutes[at] = data["minutes"][rows]
        acted[at] = True
    return {"entry": entry, "base": base, "challenger": chal, "minutes": minutes, "hold": hold, "acted": acted, **who}


def pick_margin(pred: np.ndarray, data: Dict[str, np.ndarray]) -> Tuple[float, Dict[str, Any]]:
    """The validation month's margin: the one that gains most over the base exit with at least MIN_ACTS exits; none pays:
    infinity (the policy never acts)."""
    best, said = float("inf"), {}
    top = 0.0
    for m in MARGINS:
        t = per_trade(data, act(pred, data["trade"], m))
        gain = float((t["challenger"] - t["base"]).sum())
        said[str(m)] = {"exits": int(t["acted"].sum()), "gain_bps": round(gain, 1)}
        if int(t["acted"].sum()) >= MIN_ACTS and gain > top:
            best, top = m, gain
    return best, said


def policy_hash(model_text: str, margin: float, window: List[int], engine: Optional[str] = None) -> str:
    what = json.dumps([ENGINE if engine is None else engine, model_text, repr(margin), window, PARAMS, list(FEATURES), CHECK_MIN, CAP_MIN, COST, FUNDING, BASE])
    return hashlib.sha256(what.encode("utf-8")).hexdigest()[:16]


def split_masks(months: List[int], data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """(fit rows, validation rows, test rows, [first month, validation start, test start]): the first months fit, the next
    one picks the margin, the last ones test. PURGED: a fit row's trade has ended before the validation slice starts, a
    validation row's before the test starts."""
    months = months[-(FIT_MONTHS + VAL_MONTHS + TEST_MONTHS):]
    test_n = min(TEST_MONTHS, max(1, len(months) // 4))
    cut_val, cut_test = months[len(months) - test_n - 1], months[len(months) - test_n]
    e = data["entry"]
    return ((e < cut_val) & (data["exit"] < cut_val), (e >= cut_val) & (e < cut_test) & (data["exit"] < cut_test),
            e >= cut_test, [int(months[0]), int(cut_val), int(cut_test)])


def fit(months: List[int], data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Fit on the first months, pick the margin on the next, test on the last (see split_masks)."""
    import lightgbm as lgb
    if len(months) < 4:
        return {"skipped": f"{len(months)} usable months; at least 4 needed"}
    x = data["x"]
    fit_m, val_m, test_m, window = split_masks(months, data)
    if fit_m.sum() < 1000 or val_m.sum() < 200:
        return {"skipped": f"too few rows (fit {int(fit_m.sum())}, validation {int(val_m.sum())})"}
    rows = np.flatnonzero(fit_m)
    if len(rows) > FIT_ROWS:
        rows = rows[np.linspace(0, len(rows) - 1, FIT_ROWS).astype(int)]
    vrows = np.flatnonzero(val_m)
    learn = lgb.Dataset(x[rows], data["gain"][rows], feature_name=list(FEATURES))
    booster = lgb.train(PARAMS, learn, num_boost_round=ROUNDS,
                        valid_sets=[lgb.Dataset(x[vrows], data["gain"][vrows], reference=learn)],
                        callbacks=[lgb.early_stopping(EARLY, verbose=False)])
    sub = lambda mask: {k: v[mask] for k, v in data.items()}   # noqa: E731
    val = sub(val_m)
    margin, said = pick_margin(booster.predict(val["x"]), val)
    text = booster.model_to_string(num_iteration=booster.best_iteration)
    return {"booster": booster, "model_text": text, "margin": margin, "margins": said, "window": window,
            "hash": policy_hash(text, margin, window), "fit_rows": int(len(rows)), "val_rows": int(len(vrows)),
            "test_mask": test_m, "best_iteration": int(booster.best_iteration)}


def freeze(root: Path, got: Dict[str, Any], now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Writes the policy once under its hash with the time it was frozen; one that exists stays as it is."""
    folder = Path(root) / "models" / HOME
    meta_path = folder / f"{got['hash']}.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"hash": got["hash"], "freeze_ms": int(time.time() * 1000) if now_ms is None else int(now_ms),
            "margin": None if got["margin"] == float("inf") else got["margin"], "abstains": got["margin"] == float("inf"),
            "window": got["window"], "features": list(FEATURES), "check_min": CHECK_MIN, "cap_min": CAP_MIN, "base": BASE,
            "engine": ENGINE, "margins": got["margins"]}
    atomic_write((folder / f"{got['hash']}.txt"), got["model_text"])
    atomic_write(meta_path, json.dumps(meta, indent=1, sort_keys=True))
    return meta


def newest_policy(root: Path) -> Optional[Dict[str, Any]]:
    best = None
    for f in (Path(root) / "models" / HOME).glob("*.json"):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict) and (best is None or m.get("freeze_ms", 0) > best.get("freeze_ms", 0)):
            best = m
    return best


def versions(root: Path) -> List[Dict[str, Any]]:
    """Every frozen policy version (models/inposition/<hash>.json), oldest freeze first."""
    out = []
    for f in (Path(root) / "models" / HOME).glob("*.json"):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict) and m.get("hash") == f.stem and "freeze_ms" in m:
            out.append(m)
    return sorted(out, key=lambda m: (m["freeze_ms"], m["hash"]))


def current_rows(root: Path, window: List[int], workers: int = 1) -> Optional[Dict[str, np.ndarray]]:
    """The check rows of the running month's matured trades, from the base variant's PUBLISHED partial units
    (B170b's append: decisions before its cutoff, every one finished) and the daily candles they were made from
    (binance_candles DAILY=1). For the per-trade results after a freeze only: the fit window stays as it is. None when
    nothing is published."""
    published = oc.published(Path(root) / "logs" / "training")
    mine = [u for u in published if f"/{oc.slug(BASE)}/" in u]
    months = sorted({bc.month_ms(Path(u).name[:7]) for u in mine} - set(window))
    if not months:
        return None
    before = os.environ.get(bc.DAILY)
    os.environ[bc.DAILY] = "1"
    try:
        return dataset(root, months, workers, only={Path(u).name for u in mine})
    finally:
        if before is None:
            os.environ.pop(bc.DAILY, None)
        else:
            os.environ[bc.DAILY] = before


def joined(a: Dict[str, np.ndarray], b: Optional[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Two check-row sets as one (trade ids kept unique)."""
    if b is None or not len(b["gain"]):
        return a
    shift = int(a["trade"].max()) + 1 if len(a["trade"]) else 0
    return {k: np.concatenate([a[k], b[k] + shift if k == "trade" else b[k]]) for k in a}


def trade_results(root: Path, data: Dict[str, np.ndarray], now_ms: int) -> Dict[str, Any]:
    """B178 F2: for each frozen version, every trade of the base exit that ENTERED after its freeze, with what the frozen
    policy did there (causal: each check saw only the bars up to it; the model and margin were fixed before the trade).
    Per trade: the signal id (coin|strategy|decision ms), the base variant, the base's fixed-cost net, the net after the
    policy (the base's own when it held), and the minute it left (None: it held to the base exit). It can only end a trade
    earlier; the base exit's hard stops still apply. A version whose file no longer has its hash is left out."""
    home = _home(root)
    coins = sorted(d.name for d in home.iterdir() if d.is_dir()) if home.is_dir() else []
    out = {"made_ms": int(now_ms), "base": BASE, "versions": {}}
    for meta in versions(root):
        try:
            text = verified_text(root, meta)
        except (OSError, ValueError) as e:
            out["versions"][meta["hash"]] = {"freeze_ms": meta["freeze_ms"], "skipped": f"{type(e).__name__}: {e}"}
            continue
        margin = float("inf") if meta.get("abstains") else float(meta["margin"])
        after = data["entry"] >= meta["freeze_ms"]
        sub = {k: v[after] for k, v in data.items()}
        t = per_trade(sub, act(lgb_predict(text, sub["x"]), sub["trade"], margin)) if after.any() else per_trade(sub, after[after])
        out["versions"][meta["hash"]] = {
            "freeze_ms": int(meta["freeze_ms"]), "abstains": bool(meta.get("abstains")),
            "signal": [f"{coins[c]}|{oc.rt.STRATEGIES[s] if s >= 0 else '?'}|{int(e)}" for c, s, e in zip(t["coin"], t["strategy"], t["entry"])],
            "base_net_bps": [round(float(v), 4) for v in t["base"]],
            "net_bps": [round(float(v), 4) for v in t["challenger"]],
            "action_ms": [int(e + round(m * 60_000)) if a else None for e, m, a in zip(t["entry"], t["minutes"], t["acted"])]}
    return out


def lgb_predict(text: str, x: np.ndarray) -> np.ndarray:
    import lightgbm as lgb
    return lgb.Booster(model_str=text).predict(x) if len(x) else np.zeros(0)


def verified_text(root: Path, meta: Dict[str, Any]) -> str:
    """The frozen model's text, only when it still has the hash it was frozen under (else ValueError)."""
    text = (Path(root) / "models" / HOME / f"{meta['hash']}.txt").read_text(encoding="utf-8")
    margin = float("inf") if meta.get("abstains") else float(meta["margin"])
    # always against the engine it was frozen under (an older version is never taken on trust)
    if policy_hash(text, margin, meta["window"], meta.get("engine")) != meta["hash"]:
        raise ValueError(f"the frozen policy file {meta['hash']}.txt is not the one that was frozen")
    return text


def predict(root: Path, meta: Dict[str, Any], x: np.ndarray) -> np.ndarray:
    return lgb_predict(verified_text(root, meta), x)


def refit_due(policy: Optional[Dict[str, Any]], now_ms: int) -> bool:
    """A frozen policy stays until B152's timeout for a frozen candidate has passed (else none could ever collect its
    post-freeze trades), or until this tool's code changed (a new candidate)."""
    return (policy is None or policy.get("engine") != ENGINE
            or now_ms - int(policy["freeze_ms"]) > evidence.TIMEOUT_WEEKS * evidence.WEEK_MS)   # as evidence.ready's timeout


# ---------- the second baseline: B128's frozen-at-entry exit on the same trades (report only) ----------
B128_POLICY = "adaptive_exit.json"   # models/: B128's frozen policy (tools/adaptive_exit.py on branch b128v2)


def coin_names(root: Path) -> List[str]:
    """The coins in dataset()'s order."""
    return sorted(d.name for d in _home(root).iterdir() if d.is_dir()) if _home(root).is_dir() else []


def b128_cells(root: Path, keys: set) -> Dict[tuple, tuple]:
    """(coin, strategy, decision ms) -> (market situation, coin group), the cell B128 gives a decision, read from the round's
    replay table exactly as adaptive_exit.load reads it. Raises LookupError when there is no table."""
    import adaptive_exit as ax
    import train_all_strategies as ta
    table = oc.main_table(Path(root) / "logs" / "training")
    if table is None:
        raise LookupError("the round's replay table is not there")
    data = ta.read(table, ("strategy", "side", "btc_30d_pct", "btc_wild"))
    X, _net, ts, strat = ta.arrays(data)
    coins, coin = data["coin_names"], np.frombuffer(data["coin"], dtype=np.uint16)
    out = {}
    for k in np.flatnonzero(np.isin(ts, [key[2] for key in keys])):
        key = (coins[coin[k]], ta.STRATEGIES[int(strat[k])], int(ts[k]))
        if key in keys:
            out[key] = (ax.situation(float(X[k, 2] * X[k, 1]), float(X[k, 3])), ax.group(key[0]))
    return out


def variant_net(root: Path, variant: str, coin: str, strategy: str, ms: int, cache: Dict[tuple, Dict[tuple, tuple]],
                read: List[list]) -> Optional[tuple]:
    """(fixed-cost net, exit reason) of this exit variant on the decision, from the outcome store; None when the store has
    no such file (a variant only the newest months hold) or no such row. read: collects each unit file read (the receipt)."""
    month = time.strftime("%Y-%m", time.gmtime(ms / 1000))
    if (variant, coin, month) not in cache:
        train = _home(root).parent
        files = oc.unit_files(train, _home(root) / coin / oc.slug(variant), oc.unit_index(train), pattern=f"{month}_*.csv.gz")
        if files:
            st = files[-1].stat()
            read.append([f"{coin}/{variant}/{files[-1].name}", st.st_size, st.st_mtime_ns])
        cache[(variant, coin, month)] = {(r[0], int(r[2])): (float(r[3]), r[4]) for r in oc.read_unit(files[-1])} if files else {}
    return cache[(variant, coin, month)].get((strategy, ms))


def b128_units(root: Path, policy: Dict[str, Any], months: set) -> List[list]:
    """The outcome-store unit files a comparison with this policy can read: the variants it names (and auto_bodem, its default)
    over these months, by name, size and time. The skip signature covers them, so a changed unit gives a new report."""
    names = {"auto_bodem", *[v for v in (policy.get("cells") or {}).values() if isinstance(v, str)]}
    out = []
    train = _home(root).parent
    index = oc.unit_index(train)
    for sym in oc.scope_coins(train, index):
        d = _home(root) / sym
        for v in sorted(names):
            for f in oc.unit_files(train, d / oc.slug(v), index):
                if f.name[:7] in months:
                    st = f.stat()
                    out.append([f"{d.name}/{v}/{f.name}", st.st_size, st.st_mtime_ns])
    return out


def b128_baseline(root: Path, t: Dict[str, np.ndarray], now_ms: Optional[int] = None) -> Dict[str, Any]:
    """The same trades under B128's frozen policy (its exit, picked at entry, never changed in the trade), beside the base
    exit and this challenger, on the fixed-cost net of the outcome store (B128's own ledger rows are on the simulated one).
    Only a policy B128 registered (models/frozen.json) and has not set aside counts. Trades before its freeze plus the
    embargo are HINDSIGHT (it learned on trades like them) and are reported apart from the trades after, which are the
    comparison. Says so, with counts, when the cells do not map cleanly; says why when B128's policy or code is not there."""
    policy_file = Path(root) / "models" / B128_POLICY
    if not policy_file.is_file():
        return {"status": f"no frozen B128 policy yet (models/{B128_POLICY})"}
    try:
        import adaptive_exit as ax
    except ImportError:
        return {"status": "tools/adaptive_exit.py (B128) is not on this branch, so its pick cannot be read"}
    models, train = Path(root) / "models", Path(root) / "logs" / "training"
    fz = evidence.frozen_of(models, policy_file)
    if fz is None:
        return {"status": f"models/{B128_POLICY} is not a registered frozen candidate (models/{evidence.FROZEN}); not compared"}
    gone = evidence.set_aside(train, models, fz["code_hash"], now_ms)
    if gone:
        return {"status": f"B128's policy {fz['code_hash']} is set aside ({gone}); not compared"}
    try:
        policy = json.loads(policy_file.read_text(encoding="utf-8"))
        coins = coin_names(root)
        keys = [(coins[int(c)], oc.rt.STRATEGIES[int(s)] if 0 <= int(s) < len(oc.rt.STRATEGIES) else "?", int(ms))
                for c, s, ms in zip(t["coin"], t["strategy"], t["entry"])]
        cells = b128_cells(root, set(keys))
    except (OSError, ValueError, LookupError, KeyError, IndexError) as e:
        return {"status": f"B128's cells could not be read ({type(e).__name__}: {e})"}
    cache: Dict[tuple, Dict[tuple, tuple]] = {}
    read: List[list] = []
    unmapped = {"no cell (the decision is not in the round's table)": 0, "pick not stored for that month": 0,
                "pick's exit not finished": 0}
    picks: Dict[str, int] = {}
    entry, base, mine, theirs = [], [], [], []
    for i, key in enumerate(keys):
        cell = cells.get(key)
        if cell is None:
            unmapped["no cell (the decision is not in the round's table)"] += 1
            continue
        variant = ax.exit_id(policy, key[1], *cell)
        got = variant_net(root, variant, key[0], key[1], key[2], cache, read)
        if got is None:
            unmapped["pick not stored for that month"] += 1
            continue
        if got[1] in oc.UNFINISHED:
            unmapped["pick's exit not finished"] += 1
            continue
        picks[variant] = picks.get(variant, 0) + 1
        entry.append(key[2])
        base.append(t["base"][i])
        mine.append(t["challenger"][i])
        theirs.append(got[0])
    n, left = len(base), sum(unmapped.values())
    mean = lambda v: round(float(np.mean(v)), 2) if len(v) else None   # noqa: E731
    after = np.asarray(entry, dtype=np.int64) >= int(fz["freeze_time"]) + evidence.EMBARGO_MS
    base, mine, theirs = np.asarray(base), np.asarray(mine), np.asarray(theirs)

    def group(mask) -> Dict[str, Any]:
        return {"trades": int(mask.sum()), "base_mean_bps": mean(base[mask]), "b128_mean_bps": mean(theirs[mask]),
                "b166_mean_bps": mean(mine[mask]), "b128_minus_base_bps": mean(theirs[mask] - base[mask]),
                "b166_minus_base_bps": mean(mine[mask] - base[mask])}
    units: Dict[str, int] = {}
    for name, _size, _mt in read:
        units[name.split("/")[1]] = units.get(name.split("/")[1], 0) + 1
    table = oc.main_table(train)
    return {"status": "compared" if n else "no trade could be mapped", "cost_column": "fixed", "trades": len(keys),
            "mapped": n, "unmapped": {k: v for k, v in unmapped.items() if v}, "maps_cleanly": left == 0 and n > 0,
            "b128_picks": dict(sorted(picks.items(), key=lambda kv: -kv[1])), "policy_hash": fz["code_hash"],
            "freeze_time": int(fz["freeze_time"]), "after_its_freeze": group(after), "hindsight": group(~after),
            "note": "hindsight = trades before B128's freeze plus the embargo: it learned on trades like these, so its edge "
                    "there is no evidence; the comparison is the trades after its freeze",
            "receipt": {"policy_hash": fz["code_hash"], "freeze_time": int(fz["freeze_time"]), "table": getattr(table, "name", None),
                        "variant_units": dict(sorted(units.items())), "units_digest": hashlib.sha256(
                            json.dumps(sorted(read)).encode("utf-8")).hexdigest()[:16]}}


# ---------- the judgement: paired gain over the base exit, in the B152 ledger ----------
def ledger_line(what: str, meta: Dict[str, Any], t: Dict[str, np.ndarray], window: List[int], post_freeze: bool) -> Dict[str, Any]:
    diff = t["challenger"] - t["base"]
    chance = bootstrap.chance(t["entry"], diff, drawdown=False, block_days=7)
    return evidence.line(what, f"B166 in-position exit ({BASE}, {meta['hash']})", chance, code_hash=meta["hash"],
                         freeze_time=meta["freeze_ms"], data_window=window, post_freeze=post_freeze, cost_column="fixed",
                         months=evidence.months_of(t["entry"], diff), compared_to=COMPARED)


def summary(t: Dict[str, np.ndarray]) -> Dict[str, Any]:
    diff = t["challenger"] - t["base"]
    n = int(len(diff))
    return {"trades": n, "exits": int(t["acted"].sum()), "mean_gain_bps": round(float(diff.mean()), 2) if n else None,
            "base_mean_bps": round(float(t["base"].mean()), 2) if n else None,
            "challenger_mean_bps": round(float(t["challenger"].mean()), 2) if n else None,
            "earlier_by_min_mean": round(float((t["hold"] - t["minutes"])[t["acted"]].mean()), 1) if t["acted"].any() else None}


def inputs_signature(root: Path, window: List[int], policy: Optional[Dict[str, Any]], now_ms: int) -> str:
    """What a run reads, without reading it: this tool's code, the window's months, the stored base-variant files and the
    candle files of those months (names, sizes, times), the frozen policy and whether a refit is due. The same signature
    means the same report, so the round's step skips (the B164b rule: skip only on every real input)."""
    home, folder, seen = _home(root), Path(root) / "data" / "klines", []
    months = {time.strftime("%Y-%m", time.gmtime(lo / 1000)) for lo in window}
    index = oc.unit_index(home.parent)
    for sym in oc.scope_coins(home.parent, index):
        d = home / sym
        for f in oc.unit_files(home.parent, d / oc.slug(BASE), index):
            if f.name[:7] in months:
                st = f.stat()
                seen.append([f"{d.name}/{f.name}", st.st_size, st.st_mtime_ns])
        for start, f in bc.files(folder, d.name, "1m"):
            if time.strftime("%Y-%m", time.gmtime(start / 1000)) in months:
                st = f.stat()
                seen.append([f"{d.name}/{f.name}", st.st_size, st.st_mtime_ns])
    policy_file, models, train = Path(root) / "models" / B128_POLICY, Path(root) / "models", Path(root) / "logs" / "training"
    for extra in (policy_file, oc.main_table(train)):   # the second baseline
        st = extra.stat() if extra is not None and extra.is_file() else None
        seen.append([extra.name if st else None, st.st_size if st else None, st.st_mtime_ns if st else None])
    try:
        cells = json.loads(policy_file.read_text(encoding="utf-8")) if policy_file.is_file() else {}
    except (OSError, ValueError):
        cells = {}
    fz = evidence.frozen_of(models, policy_file) if policy_file.is_file() else None
    seen.append([fz["code_hash"] if fz else None, fz["freeze_time"] if fz else None,
                 evidence.set_aside(train, models, fz["code_hash"], now_ms) if fz else None])
    seen.extend(b128_units(root, cells if isinstance(cells, dict) else {}, months))
    frozen = evidence.file_hash(Path(root) / "models" / HOME / f"{policy['hash']}.txt") if policy else None
    return hashlib.sha256(json.dumps([ENGINE, window, seen, policy.get("hash") if policy else None, frozen,
                                      refit_due(policy, now_ms), sorted(oc.published(train))   # the running month
                                      ]).encode("utf-8")).hexdigest()[:16]


def run(root: Path, workers: int = 1, now_ms: Optional[int] = None) -> Dict[str, Any]:
    root = Path(root)
    train = root / "logs" / "training"
    made = {"made": time.strftime("%Y-%m-%d %H:%M"), "base": BASE, "check_min": CHECK_MIN, "engine": ENGINE,
            "scope": "Training only; leaving now is the only action (a stop pulled to the market). Pulling a stop to a level "
                     "without leaving is NOT built (a separate build). Judged apart from B128's exits, in the B152 ledger.",
            "not_done": ["stop moved to a level without leaving", "calibrated cost of an unplanned exit"],
            "second_baseline": "B128's frozen-at-entry exit on the same trades: report only, fixed-cost net, beside the base "
                               "exit and this challenger (b128_baseline)"}
    months = usable_months(root, now_ms)
    if len(months) < 4:
        made["skipped"] = f"{len(months)} usable months of the base variant; at least 4 needed"
        atomic_write(train / STATUS, json.dumps(made, indent=1))
        return made
    window = months[-(FIT_MONTHS + VAL_MONTHS + TEST_MONTHS):]
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    policy = newest_policy(root)
    try:
        before = json.loads((train / STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    if isinstance(before, dict) and "skipped" not in before and before.get("signature") == inputs_signature(root, window, policy, now):
        return {**before, "unchanged": f"unchanged since {before.get('made')}"}   # nothing it reads has changed: the report stands
    if policy is not None and not refit_due(policy, now):
        try:
            verified_text(root, policy)
        except (OSError, ValueError) as e:   # a frozen policy that was changed is not used
            made["skipped"] = f"{type(e).__name__}: {e}"
            atomic_write(train / STATUS, json.dumps(made, indent=1))
            return made
    data = dataset(root, window, workers)
    if refit_due(policy, now):
        got = fit(window, data)
        if "skipped" in got:
            made["skipped"] = got["skipped"]
            atomic_write(train / STATUS, json.dumps(made, indent=1))
            return made
        policy = freeze(root, got, now_ms)
        made["fit"] = {"rows": got["fit_rows"], "validation_rows": got["val_rows"], "best_iteration": got["best_iteration"],
                       "margins": got["margins"]}
        test_mask = got["test_mask"]
    else:
        test_mask = data["entry"] >= policy["window"][2]
    made["policy"] = {k: policy[k] for k in ("hash", "freeze_ms", "margin", "abstains", "window")}
    margin = float("inf") if policy.get("abstains") else float(policy["margin"])
    lines = []
    test = {k: v[test_mask & (data["entry"] < policy["freeze_ms"])] for k, v in data.items()}   # not after the freeze: that is its own line
    t = per_trade(test, act(predict(root, policy, test["x"]), test["trade"], margin))
    made["test"] = summary(t)
    made["b128_baseline"] = b128_baseline(root, t, now)
    if len(t["entry"]):
        lines.append(ledger_line("in-position exit, months after the fit", policy, t, [int(test["entry"].min()), int(test["entry"].max())], False))
    after = data["entry"] >= policy["freeze_ms"]
    if after.any():   # trades entered after the freeze: the line that may become credible
        post = {k: v[after] for k, v in data.items()}
        p = per_trade(post, act(predict(root, policy, post["x"]), post["trade"], margin))
        made["after_freeze"] = summary(p)
        made["after_freeze_b128_baseline"] = b128_baseline(root, p, now)
        lines.append(ledger_line("in-position exit, after its freeze", policy, p, [int(post["entry"].min()), int(post["entry"].max())], True))
    written = evidence.append(train, lines) if lines else []
    atomic_write(train / TRADES, json.dumps(trade_results(root, joined(data, current_rows(root, window, workers)), now)))   # B178 F2
    made["ledger"] = [{"what": r["what"], "label": r["label"], "why": r["why"]} for r in written]
    made["signature"] = inputs_signature(root, window, policy, now)
    atomic_write(train / STATUS, json.dumps(made, indent=1))
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B166: the in-position exit challenger (training only).")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    got = run(Path(a.root), a.workers)
    print(got.get("skipped") or got.get("unchanged") or f"In-position challenger: {got['test']['trades']} test trades, {got['test']['exits']} exits, "
          f"mean gain {got['test']['mean_gain_bps']} bps over the base exit ({', '.join(r['label'] for r in got['ledger']) or 'no ledger line'}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
