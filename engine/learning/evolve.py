"""The strategy search
engine. A round step after the loss review, on the newest replay table.

A candidate = one of today's strategies (the entry) + skip-filters on inputs Live and Demo read at the decision
(LIVE_COLS: the one model's inputs and btc_wild; a cut fixed when the candidate is made) + maybe one market situation
(B65's six) + maybe one coin group + an exit: the table's own ("base") or Cow Milker ("cow", from the cow replay table,
B126, where the same signal is there). Each round it makes POP candidates: the best KEEP of the last round, plain
strategies, seeds from the situation map's and the loss review's findings, small changes to the best (add, drop or
shift a filter, a situation, a coin group, the exit) and mixes of two good ones of the same strategy.
Judged twice:
  1. this round, on the table: at least MIN_TRADES trades, ranked on the worse of its two halves (per trade, after
     costs): a candidate must earn in both;
  2. on the trades it has not seen: B235: every round keeps
     the table's last VALIDATE_MS apart; candidates, their cuts and their fitness come only from the trades before it
     (seed filters are drawn from those trades, not from the situation map or loss review, which saw everything), and
     every candidate (this round's and last round's) is then tested on the trades after its own cut. At least
     UNSEEN_MIN trades, above zero per trade, B32's chance test with Benjamini-Hochberg over every candidate tested that
     round, and the same sign in most months: "proven"; enough trades but not that: "rejected"; fewer: "not enough
     trades yet". Every test is one look in the one ledger (tools/evidence), so the many-tests count stays honest.
The best EVO_MAX proven, not retired, go to the Demo paper lab as "evo-..." accounts (logs/training/evolve_accounts.json,
read by paper_lab.new_accounts at Demo's start), beside every existing account; an evo account with RETIRE_N paper trades
and no profit retires. Every candidate gets a plain-words ledger row. Never to Live by itself (B127 decides that).
Shortcut (the cheapest version first): entry settings (lookback, thresholds) are not varied; that needs a replay per
setting, a B number of its own. A report only for the bot: Demo's evo accounts are paper. Not investment advice.

  .venv\\Scripts\\python.exe tools\\evolve.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import loss_review as lr  # noqa: E402
import situation_map as sm  # noqa: E402
import train_all_strategies as ta  # noqa: E402
import retrain_requests  # noqa: E402  B319: Demo accounts without a trade for 24 h

POP, KEEP, MIN_TRADES, UNSEEN_MIN, MONTH_LEAST = 40, 10, 300, 100, 30
VALIDATE_MS = 91 * 86_400_000   # the table's last 13 weeks, kept apart from the search every round
SEED_N = 20                     # in-sample seed filters a round draws (strategy, input, side)
LOOK = "B131 strategy search: unseen trades"
EVO_MAX, RETIRE_N = 4, 100
LIVE_COLS = tuple(c for c in (*ta.INPUTS, "btc_wild") if c not in ("strategy", "side"))
SITUATIONS = tuple(lr.situation_name(c) for c in range(6))
ACCOUNTS = "evolve_accounts.json"   # in logs/training: what the paper lab adds
FOCUS_N = 12   # extra candidates per strategy a flagged Demo account asked for
FOCUS_HOW = "B319 re-search: its Demo account made no trade in 24 h"


def key(c: Dict[str, Any]) -> str:
    f = ";".join(f"{col}:{side}:{cut:.6g}" for col, side, cut in sorted(c["filters"]))
    return f"{c['strategy']}|{c['situation']}|{c['coins']}|{c['exit']}|{f}"


def words(c: Dict[str, Any]) -> str:
    out = c["strategy"]
    out += "" if c["situation"] == "all markets" else f", only in {c['situation']} markets"
    out += "" if c["coins"] == "all coins" else f", only on {c['coins']}"
    out += "".join(f", skipping trades when {col} is in its {side} part (cut {cut:.4g})" for col, side, cut in c["filters"])
    return out + (", with the Cow Milker exit" if c["exit"] == "cow" else ", with its own exit")


def cow_net(d: Dict[str, Any], table: Path, train: Path, paired=None):
    """Matched Cow return per primary decision; unavailable comparisons produce no eligible Cow rows."""
    import numpy as np
    from tools import outcomes

    if paired is None:
        _, cow, c, reason = outcomes.read_cow_pair(train, table, lambda read: read(table, ("strategy",)))
    else:
        cow, c, reason = paired
    d["cow_wait"] = reason or ("WAIT: no Cow replay is available" if cow is None else None)
    out = np.full(len(d["net"]), np.nan, dtype=np.float32)
    if cow is None:
        return out
    if c is None:
        c = ta.read(cow, ("strategy",))
    names = {n: k for k, n in enumerate(d["coin_names"])}
    ccoin = np.array([names.get(n, -1) for n in c["coin_names"]] or [-1])[np.frombuffer(c["coin"], dtype=np.uint16)]
    _x, cnet, cts, cstrat = ta.arrays(c)
    ok = (ccoin >= 0) & (cstrat < len(ta.STRATEGIES))   # a B275 row is not an agent strategy
    k_cow = (cts[ok].astype(np.int64) << 14) | (cstrat[ok].astype(np.int64) << 10) | ccoin[ok].astype(np.int64)
    k_d = (d["ts"].astype(np.int64) << 14) | (d["strat"].astype(np.int64) << 10) | d["coin"].astype(np.int64)
    order = np.argsort(k_cow)
    at = np.clip(np.searchsorted(k_cow[order], k_d), 0, max(len(order) - 1, 0))
    if len(order):
        hit = k_cow[order][at] == k_d
        out[hit] = cnet[ok][order][at[hit]]
    return out


def load(table: Path, train: Path) -> Dict[str, Any]:
    from tools import outcomes

    d, cow, selected, reason = outcomes.read_cow_pair(train, table, lambda read: lr.load(table, reader=read))
    d["net_cow"] = cow_net(d, table, train, (cow, selected, reason))
    return d


def rows_of(d: Dict[str, Any], c: Dict[str, Any]):
    """The trades a candidate takes (a mask), and its net per row."""
    import numpy as np
    m = d["strat"] == ta.STRATEGIES.index(c["strategy"])
    if c["situation"] != "all markets":
        m &= d["sit"] == SITUATIONS.index(c["situation"])
    if c["coins"] != "all coins":
        m &= d["group"] == sm.GROUPS.index(c["coins"])
    with np.errstate(invalid="ignore"):
        for col, side, cut in c["filters"]:
            x = d["X"][:, d["at"][col]]
            m &= ~((x >= cut) if side == "top" else (x <= cut))
    net = d["net_cow"] if c["exit"] == "cow" else d["net"]
    return m & ~np.isnan(net), net


def months(ts, net) -> List[bool]:
    import numpy as np
    m = ts.astype("datetime64[ms]").astype("datetime64[M]")
    return [bool(net[m == k].mean() > 0) for k in np.unique(m) if (m == k).sum() >= MONTH_LEAST]


def score(d: Dict[str, Any], c: Dict[str, Any]) -> Dict[str, Any]:
    """This round, in-sample: trades, per trade, both halves, months above zero; fitness the worse half."""
    import numpy as np
    m, net = rows_of(d, c)
    n = int(m.sum())
    if n < MIN_TRADES:
        return {"n": n, "fitness": None}
    ts, x = d["ts"][m], net[m]
    mid = np.median(ts)
    halves = [float(x[ts < mid].mean()) if (ts < mid).any() else 0.0, float(x[ts >= mid].mean())]
    signs = months(ts, x)
    return {"n": n, "per_trade_bps": round(float(x.mean()), 2), "halves_bps": [round(h, 2) for h in halves],
            "months": len(signs), "months_above": int(sum(signs)), "fitness": round(min(halves), 2)}


def unseen(d: Dict[str, Any], c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The candidate on the trades after its own cut (B235: the kept-apart weeks, or newer candles)."""
    m, net = rows_of(d, c)
    m &= d["ts"] > c["until_ms"]
    n = int(m.sum())
    if n == 0:
        return None
    x, ts = net[m], d["ts"][m]
    signs = months(ts, x)
    p = bootstrap.chance(ts, x, drawdown=False)["p"] if n >= UNSEEN_MIN else None
    return {"n": n, "per_trade_bps": round(float(x.mean()), 2), "p": p, "months": len(signs), "months_above": int(sum(signs))}


def thirds_cut(d: Dict[str, Any], c: Dict[str, Any], col: str, side: str, share: float = 1 / 3) -> Optional[float]:
    import numpy as np
    m, _net = rows_of(d, {**c, "filters": []})
    x = d["X"][m, d["at"][col]]
    x = x[~np.isnan(x)]
    if len(x) < 3 * MIN_TRADES:
        return None
    return float(np.quantile(x, 1 - share if side == "top" else share))


def seeds(d: Dict[str, Any], train: Path, rng: Optional[random.Random] = None) -> List[Dict[str, Any]]:
    """Plain strategies, and one filter each: B235 (rng given) SEED_N drawn from the in-sample trades `d` alone;
    otherwise (the old way) from the situation map's and the loss review's findings."""
    import numpy as np
    base = {"situation": "all markets", "coins": "all coins", "exit": "base", "filters": []}
    out = [{**base, "strategy": ta.STRATEGIES[int(s)], "how": "plain"} for s in np.unique(d["strat"])
           if 0 <= s < len(ta.STRATEGIES)]
    if rng is not None:
        cols = [c for c in LIVE_COLS if c in d["at"]]
        for _ in range(SEED_N if cols and out else 0):
            c = {**rng.choice(out), "how": "an in-sample seed"}
            col, side = rng.choice(cols), rng.choice(("top", "bottom"))
            cut = thirds_cut(d, c, col, side)
            if cut is not None:
                out.append({**c, "filters": [[col, side, cut]]})
        return out
    found = []
    for name, keys in (("situation_map.json", ("survivors", "strongest")), ("loss_review.json", ("ideas",))):
        try:
            got = json.loads((Path(train) / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for k in keys:
            for t in got.get(k) or []:
                if t.get("column") in LIVE_COLS and t.get("strategy") in ta.STRATEGIES and (
                        t.get("result") == "net_bps" or "skip" in t):
                    side = t.get("skip") or ("bottom" if t["diff_bps"] > 0 else "top")
                    found.append((t["strategy"], t.get("situation", "all markets"), t.get("coins", "all coins"),
                                  t["column"], side, name))
    for strategy, situation, coins, col, side, src in found:
        c = {**base, "strategy": strategy, "situation": situation, "coins": coins, "how": f"seed from {src}"}
        cut = thirds_cut(d, c, col, side)
        if cut is not None:
            out.append({**c, "filters": [[col, side, cut]]})
    return out


def mutate(d: Dict[str, Any], c: Dict[str, Any], pool: List[Dict[str, Any]], rng: random.Random, cow: bool):
    child = {**c, "filters": [list(f) for f in c["filters"]], "how": "a small change"}
    move = rng.choice(["add", "drop", "shift", "situation", "coins", "exit"])
    mine = [f for p in pool if p["strategy"] == c["strategy"] for f in p["filters"]]
    if move == "add" and mine:
        f = rng.choice(mine)
        if f[0] not in [g[0] for g in child["filters"]]:
            child["filters"].append(list(f))
    elif move == "drop" and child["filters"]:
        child["filters"].pop(rng.randrange(len(child["filters"])))
    elif move == "shift" and child["filters"]:
        f = rng.choice(child["filters"])
        cut = thirds_cut(d, child, f[0], f[1], rng.choice([0.2, 0.25, 1 / 3, 0.4, 0.5]))
        f[2] = cut if cut is not None else f[2]
    elif move == "situation":
        child["situation"] = rng.choice(("all markets", *SITUATIONS))
    elif move == "coins":
        child["coins"] = rng.choice(("all coins", *sm.GROUPS))
    elif move == "exit" and cow:
        child["exit"] = "cow" if c["exit"] == "base" else "base"
    return child


def mix(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    cols = {f[0]: f for f in (*a["filters"], *b["filters"])}
    return {**a, "filters": [list(f) for f in cols.values()], "how": "a mix of two"}


def paper(root: Path) -> Dict[str, Dict[str, float]]:
    """The evo accounts' paper trades so far: count and net (US$)."""
    out: Dict[str, Dict[str, float]] = {}
    f = Path(root) / "logs" / "paper_lab" / "trades.jsonl"
    for t in read_jsonl(f, containing=('"evo-',)):
        a = out.setdefault(t["account"], {"n": 0, "net": 0.0})
        a["n"] += 1
        a["net"] += float(t.get("net") or 0)
    return out


def account_name(c: Dict[str, Any]) -> str:
    return f"evo-{c['id']} {c['strategy']} fut 10x"


def before(d: Dict[str, Any], cut: int) -> Dict[str, Any]:
    """The table's rows up to and including `cut` (every per-row array cut the same way)."""
    keep, n = d["ts"] <= cut, len(d["ts"])
    return {k: (v[keep] if getattr(v, "shape", None) and len(v) == n else v) for k, v in d.items()}


def answer(u: Dict[str, Any]) -> str:
    return "proven" if u["passed"] else "rejected" if u["n"] >= UNSEEN_MIN else "not enough trades yet"


def run(table: Path, train: Path, root: Path, prev: Dict[str, Any], focus=()) -> Dict[str, Any]:
    import numpy as np
    started = time.time()
    whole = load(table, train)
    end = int(whole["ts"].max()) if len(whole["ts"]) else 0
    cut = end - VALIDATE_MS   # the search sees only the trades up to here
    d = before(whole, cut)
    cow = bool((~np.isnan(d["net_cow"])).any())
    rng = random.Random(table.name)
    tested = []
    # 1. this round's population
    pool = seeds(d, train, rng)
    previous = prev.get("population") or []
    withheld = bool(whole.get("cow_wait"))
    deferred = [c for c in previous if withheld and c["exit"] == "cow"]
    best = sorted([c for c in previous if not (withheld and c["exit"] == "cow") and c.get("score", {}).get("fitness") is not None
                   and c.get("until_ms", end) <= cut],   # only candidates made without the kept-apart weeks
                  key=lambda c: -c["score"]["fitness"])[:KEEP]
    pop: Dict[str, Dict[str, Any]] = {}
    for c in [*best, *pool]:
        pop.setdefault(key(c), c)
    parents = best or pool
    tries = 0
    while len(pop) < POP and parents and tries < POP * 10:
        tries += 1
        a = rng.choice(parents)
        same = [p for p in parents if p["strategy"] == a["strategy"] and p is not a]
        child = mix(a, rng.choice(same)) if same and rng.random() < 0.3 else mutate(d, a, pool, rng, cow)
        pop.setdefault(key(child), child)
    for s in focus:   # more changes of the entry filters, situation, coins and exit of a flagged account's strategy
        mine, made = [c for c in pop.values() if c["strategy"] == s], 0
        for _ in range(FOCUS_N * 10 if mine else 0):
            child = {**mutate(d, rng.choice(mine), pool, rng, cow), "how": FOCUS_HOW}
            if key(child) not in pop:
                pop[key(child)] = child
                mine.append(child)
                made += 1
            if made >= FOCUS_N:
                break
    made, until = time.strftime("%Y-%m-%d %H:%M"), cut
    population, born = [], {key(c): c.get("born") for c in prev.get("population") or []}
    for k, c in pop.items():
        if withheld and c["exit"] == "cow":
            continue
        c = {n: v for n, v in c.items() if n not in ("score", "unseen")}
        c["id"] = hashlib.sha1(k.encode()).hexdigest()[:6]   # the same candidate keeps its id round after round
        c["born"] = born.get(k) or made
        c["until_ms"] = until
        c["score"] = score(d, c)
        c["words"] = words(c)
        population.append(c)
    population.sort(key=lambda c: -(c["score"]["fitness"] if c["score"]["fitness"] is not None else -1e9))
    # 2. every candidate, this round's and last round's, on the trades after its own cut (B235: every round)
    tried = {}
    for c in [*population, *(prev.get("population") or [])]:
        tried.setdefault(key(c), c)
    for c in tried.values():
        if withheld and c["exit"] == "cow":
            continue
        try:
            got = unseen(whole, c) or {"n": 0, "per_trade_bps": 0.0, "p": None, "months": 0, "months_above": 0}
        except (KeyError, ValueError):
            continue   # a column or strategy this table no longer has
        tested.append({**c, "unseen": got})   # every candidate gets an answer, a zero-trade one too
    with_p = [t["unseen"] for t in tested if t["unseen"]["p"] is not None]
    if with_p:
        sm.holds(with_p, sm.Q)
    proven = dict(prev.get("proven") or {})
    lines = []
    for t in tested:
        u = t["unseen"]
        u["passed"] = bool(u["n"] >= UNSEEN_MIN and u["per_trade_bps"] > 0 and u.get("holds")
                           and (not u["months"] or u["months_above"] * 2 > u["months"]))
        u["answer"] = answer(u)
        if u["passed"]:
            proven[t["id"]] = {**{k: t[k] for k in ("id", "strategy", "situation", "coins", "exit", "filters")}, "unseen": u,
                               "words": words(t)}
        if u["n"]:   # a look only where there was something to test
            lines.append(evidence.line(LOOK, f"{t['id']}:{key(t)}", {"n": u["n"], "mean": u["per_trade_bps"], "p": u["p"]},
                                       data_window=[int(t["until_ms"]), end], cost_column="fixed",
                                       compared_to="no trade", manifest_id=table.name))
    evidence.append(train, lines)   # one look per candidate and window; the same look again adds nothing
    # retire losers on paper
    trades, retired = paper(root), set(prev.get("retired") or [])
    for cid, p in proven.items():
        got = trades.get(account_name(p))
        if got and got["n"] >= RETIRE_N and got["net"] <= 0:
            retired.add(cid)
    b319 = {}
    for s in focus:   # three answers per flagged strategy; a proven version is frozen and offered to Demo
        mine = [t for t in tested if t["strategy"] == s and t.get("how") == FOCUS_HOW]
        won = [t["id"] for t in mine if t["unseen"]["passed"]]
        b319[s] = (f"proven: {', '.join(won)}, offered to Demo next to the old account" if won
                   else f"rejected: {len(mine)} versions, none proven on unseen trades" if any(t["unseen"]["n"] >= UNSEEN_MIN for t in mine)
                   else f"not enough evidence yet: {len(mine)} versions, too few unseen trades" if mine
                   else "not enough evidence yet: the replay table holds no trades of this strategy")
    picked = sorted((p for cid, p in proven.items() if cid not in retired), key=lambda p: -p["unseen"]["per_trade_bps"])[:EVO_MAX]
    return {"made": made, "table": table.name, "seconds": round(time.time() - started, 1), "cow_exit": cow,
            "cow_wait": whole.get("cow_wait"), "population": [*population, *deferred], "tested": tested, "proven": proven,
            "retired": sorted(retired), "b319": b319,
            "accounts": [{"name": account_name(p), "strategy": p["strategy"], "id": p["id"],
                          "evo": {k: p[k] for k in ("situation", "coins", "exit", "filters")}, "words": p["words"]}
                         for p in picked]}


def report(got: Dict[str, Any]) -> str:
    out = [f"STRATEGY SEARCH (B131), made {got['made']}, on {got['table']}, "
           f"{got['seconds']:.0f} s", "",
           f"THIS ROUND: {len(got['population'])} candidates; the best by the worse of its two halves (after costs):"]
    if got.get("cow_wait"):
        out.append(got["cow_wait"])
    for c in got["population"][:10]:
        s = c["score"]
        if s["fitness"] is None:
            break
        out.append(f"  {c['id']}: {c['words']}. {s['n']} trades, {s['per_trade_bps'] / 100:+.2f}% a trade, halves "
                   f"{s['halves_bps'][0] / 100:+.2f}% and {s['halves_bps'][1] / 100:+.2f}%, {s['months_above']} of "
                   f"{s['months']} months above zero ({c['how']})")
    out += ["", "EVERY CANDIDATE ON TRADES IT HAD NOT SEEN (the kept-apart weeks; many-tests correction over them):"]
    out += [f"  {t['id']}: {t['words']}: {t['unseen']['n']} trades, {t['unseen']['per_trade_bps'] / 100:+.2f}% a trade: "
            + t["unseen"].get("answer", "PROVEN" if t["unseen"]["passed"] else "not proven").upper()
            for t in got["tested"]] or ["  none yet"]
    out += ["", f"DEMO PAPER ACCOUNTS (at most {EVO_MAX}; they start at Demo's next start):"]
    out += [f"  {a['name']}: {a['words']}" for a in got["accounts"]] or ["  none yet: nothing proven"]
    out += [f"  retired: {', '.join(got['retired'])}"] if got["retired"] else []
    out += ["", "DEMO ACCOUNTS WITHOUT A TRADE FOR 24 H, RE-SEARCHED (B319):"]
    out += [f"  {s}: {a}" for s, a in (got.get("b319") or {}).items()] or ["  none asked"]
    out += ["", "NOTES", "  - Entry settings are not varied yet (needs a replay per setting).",
            "  - Paper only; never to Live by itself. Not investment advice.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B131: the strategy search engine on the newest replay table.")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="")
    a = ap.parse_args(argv)
    train = Path(a.root) / "logs" / "training"
    table = ta.newest_table(train, a.table)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    try:
        prev = json.loads((train / "evolve.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = {}
    asked = retrain_requests.take(a.root, table.name, time.time())   # never raises; {} without requests
    got = run(table, train, Path(a.root), prev, focus=sorted(set(asked.values())))
    retrain_requests.answer(a.root, table.name, got["b319"])
    atomic_write(train / "evolve.json", json.dumps(got))
    atomic_write(train / ACCOUNTS, json.dumps(got["accounts"]))
    atomic_write((train / f"evolve_{time.strftime('%Y%m%d-%H%M')}.txt"), report(got))
    print(f"Strategy search (B131) on {table.name}: {len(got['population'])} candidates, {len(got['tested'])} tested on "
          f"unseen trades, {len(got['accounts'])} evo paper accounts, {got['seconds']:.0f} s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
