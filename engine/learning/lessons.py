"""What the saved old years teach by themselves: in which market a strategy loses more than luck can explain.

A lesson is found on the older years and proven on the last two years before the end of learning, which had no part in finding
it. Proven "stay out" lessons are obeyed by round_decision.decide, the same in the exam, Demo and Live. Whether another exit
would have been better is measured in the same way and only shown.

The winners list  is found and proven on the same two periods: per strategy and market at most one entry filter with
one saved exit, and only when it earned after the round's full costs in both. The model learns only from the trades of that list and only
those may trade.
"""
from functools import lru_cache

from engine.learning import evidence, holdout, manifest
from engine.learning.adaptive_exit import DOWN, MOODS, TRENDS, UP, WILD_AT

DAY_MS, PROOF_WEEKS, LEAST, DRAWS = 86_400_000, 104, 200, 10_000
FIRST = holdout._ms("2020-01") // DAY_MS
MARKETS = tuple(f"{trend}, {mood}" for trend in TRENDS[:3] for mood in MOODS[:2])
PROVEN, TWICE, LOST, LUCK, FEW = ("proven", "won twice, not proven", "it did not earn again, or traded too little, in the last two years",
                                  "no gain beyond luck in the years before", "too few trades in the years before")
UNPROVEN = "Its lines won in both periods, but that can be luck: the exam decides."
OTHER_EXIT = "other exit"   # beside the strategy's own: what the other saved exit made more, before the slippage of either


NO_VOLUME = "Filters on minute volume are not tried: Training reads Binance's volume, Demo and Live read OKX's."


def filters_of(registry):
    """{strategy: its entry filters to try, its own setting first}: the engine's ranges, or the owner's own tests, and a fall of open interest
    (strategy_registry.OI_FALLS). Never one on volume: it would let other signals through in Demo and Live than here. What is left out is named."""
    from engine.learning.strategy_registry import OI_FALL, OI_FALLS

    out, left = {}, []
    for name, spec in registry.items():
        tried = [dict(spec.defaults), *(option["parameters"] for option in spec.options() if option["exit"] == spec.reference)]
        out[name] = [got for got in tried if not got["min_dollar_volume"]]
        if name in OI_FALLS:
            out[name].append({**out[name][0], OI_FALL: OI_FALLS[name]})
        left += [f"{name} {got['min_dollar_volume']:g}" for got in tried if got["min_dollar_volume"]]
    if left:
        print(f"{NO_VOLUME} Left out: {', '.join(left)}.", flush=True)
    return out


def book(actions, until_ms, filters=None):
    """Empty sums per strategy, market and day: result, trades, trades won and when the last of that day's results was known.
    filters: also per strategy, setting (each filter with each exit it may use) and market, for the winners list."""
    import numpy as np

    names = sorted(spec["strategy"] for spec in actions)
    shape = (len(names), len(MARKETS), until_ms // DAY_MS - FIRST + 1)
    tried = {} if filters is None else {"actions": actions, "settings": {spec["strategy"]: {
        "tried": [(parameters, exit_id) for parameters in filters[spec["strategy"]] for exit_id in spec["allowed_exits"]]} for spec in actions}}
    for got in tried.get("settings", {}).values():
        got.update({name: np.zeros((len(got["tried"]), *shape[1:]), kind) for name, kind in (("net", float), ("trades", np.int64), ("known", np.int64))})
    return {"names": names, "filled": {}, "rows": 0, **tried, **{kind: {"net": np.zeros(shape), "trades": np.zeros(shape, np.int64), "won": np.zeros(shape, np.int64),
                                      "known": np.zeros(shape, np.int64)} for kind in ("own", OTHER_EXIT)}}


def markets_of(part):
    """The market of every row of a part as its place in MARKETS, and whether it is known: without it the engine skips the signal."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES

    trend, wild = (part["x"][:, FEATURES.index(name)] for name in ("market_btc_30d_pct", "btc_wild"))
    return (np.where(trend > UP, 0, np.where(trend < DOWN, 1, 2)) * 2 + (wild >= WILD_AT),
            np.isfinite(trend) & np.isfinite(wild) & (wild >= 0))


def add(days, part, keep, nets, *, controls=None, also=()):
    """One saved part. keep: its rows of the strategies' own exits this round may use; nets: their results after its costs.
    also: its rows of their other exits, with results after the same costs, for the winners list only."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES

    actions = part["actions"].tolist()
    if controls is None:
        basis = part["fixed"]
    else:
        # Settled rows share a cutoff and have already been bound to their exact roster identity.
        control = np.asarray([tuple(action) in controls for action in actions] + [False])[part["action"][keep]]
        other, keep = keep[~control], keep[control]
        basis = part["settled_net_bps"]
    days["rows"] += len(keep)
    for name, filled in zip(FEATURES, np.isfinite(part["x"][keep]).sum(axis=0).tolist()):
        days["filled"][name] = days["filled"].get(name, 0) + filled
    market, clear = markets_of(part)
    of = np.asarray([days["names"].index(a) if a in days["names"] else -1 for a, _, _ in actions] + [-1])[part["action"]]
    day = part["ms"] // DAY_MS - FIRST
    clear &= (day >= 0) & (day < days["own"]["net"].shape[2])   # a day outside the book is after the last end of learning

    def count(kind, rows, results, known):
        at = of[rows], market[rows], day[rows]
        np.add.at(days[kind]["net"], at, results)
        np.add.at(days[kind]["trades"], at, 1)
        np.add.at(days[kind]["won"], at, results > 0)
        np.maximum.at(days[kind]["known"], at, known)

    if "settings" in days:
        rows = np.concatenate([keep, np.asarray(also, dtype=np.int64)]).astype(np.int64)
        _count_settings(days, part, rows[clear[rows]], nets, of, market, day)
    own = keep[clear[keep]]
    count("own", own, nets[own], part["known"][own])
    key = part["ms"] * 1024 + of
    if controls is None:
        own_kind = np.asarray([exit_id.startswith("b443") for _, _, exit_id in actions] + [False])[part["action"]]   # its settings are no other exits
        other = np.setdiff1d(np.flatnonzero((of >= 0) & ~own_kind), keep)
    order = own[np.argsort(key[own], kind="stable")]
    if len(order) and len(other):   # the same signal with the strategy's other saved exit
        at = np.minimum(np.searchsorted(key[order], key[other]), len(order) - 1)
        same = key[order[at]] == key[other]
        if controls is not None:
            side = part["x"][:, FEATURES.index("side")]
            same &= side[order[at]] == side[other]
        mine, other = order[at[same]], other[same]
        count(OTHER_EXIT, mine, basis[other] - basis[mine], np.maximum(part["known"][mine], part["known"][other]))


def _passes(part):
    """filter -> which rows of a part it lets through. Signals of one minute share the three numbers it reads: each is asked once."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES
    from engine.learning.strategy_registry import accepts

    fall = np.nan_to_num(part["x"][:, FEATURES.index("oi_1h_pct")].astype(np.float64), nan=np.inf)   # unknown: nan would never be the same twice
    liquidity, which = np.unique(np.stack([part["range"], part["volume"], fall], axis=1), axis=0, return_inverse=True)
    liquidity, which, known = liquidity.tolist(), which.reshape(-1), {}

    def passes(parameters):
        key = tuple(sorted(parameters.items()))
        if key not in known:
            known[key] = np.asarray([accepts(parameters, *numbers) for numbers in liquidity], dtype=bool)[which]
        return known[key]

    return passes


def _exits(part):
    import numpy as np

    return np.asarray([exit_id for _, _, exit_id in part["actions"].tolist()] + [""])[part["action"]]


def _count_settings(days, part, rows, nets, of, market, day):
    import numpy as np

    exits, passes = _exits(part), _passes(part)
    for name, got in days["settings"].items():
        mine = rows[of[rows] == days["names"].index(name)]
        for j, (parameters, exit_id) in enumerate(got["tried"] if len(mine) else ()):
            at = mine[passes(parameters)[mine] & (exits[mine] == exit_id)]
            np.add.at(got["net"][j], (market[at], day[at]), nets[at])
            np.add.at(got["trades"][j], (market[at], day[at]), 1)
            np.maximum.at(got["known"][j], (market[at], day[at]), part["known"][at])


def on_the_list(part, listed):
    """Which rows of a part are trades of the winners list: its strategy, in its market, with its filter and its exit."""
    import numpy as np

    (market, clear), exits, passes = markets_of(part), _exits(part), _passes(part)
    strategies = np.asarray([name for name, _, _ in part["actions"].tolist()] + [""])[part["action"]]
    found = np.zeros(len(part["ms"]), dtype=bool)
    for row in listed:
        found |= clear & (strategies == row["strategy"]) & (market == MARKETS.index(row["regime"])) & (exits == row["exit"]) & passes(row["parameters"])
    return found


@lru_cache(maxsize=8)
def _drawn(blocks, draws):
    """How often each block is in each of the draws: the same draws for every idea with this many blocks."""
    import numpy as np

    pick = np.random.default_rng(32).integers(0, blocks, (draws, blocks)) + np.arange(draws)[:, None] * blocks
    return np.bincount(pick.ravel(), minlength=draws * blocks).reshape(draws, blocks).astype(float)


def _chance(net, trades):
    """The mean per trade, its 95% range and how often luck gives zero or less, on blocks of a week (as bootstrap.chance)."""
    import numpy as np

    used = trades > 0
    net, trades = net[used], trades[used]
    drawn = _drawn(len(net), DRAWS)
    means = drawn @ net / (drawn @ trades)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n": int(trades.sum()), "blocks": len(net), "block_days": 7, "mean": round(float(net.sum() / trades.sum()), 4),
            "low": round(float(low), 4), "high": round(float(high), 4), "p": round(float((means <= 0).mean()), 4)}


@lru_cache(maxsize=8)
def _signs(blocks, draws):
    import numpy as np

    return np.random.default_rng(33).choice((-1.0, 1.0), size=(draws, blocks))


def _flipped(net):
    """How often weeks like these, each with a random sign, make as much: the range above is too narrow when there are few weeks."""
    return round((1 + int((_signs(len(net), DRAWS) @ net >= net.sum()).sum())) / (DRAWS + 1), 6)


def _tested(days, sign, cell, start_ms, stop_ms, *, flip=False):
    """The chance test of one idea on the days from start_ms whose results were all known before stop_ms; None: too few.
    flip: with the sign-flip test of its weeks, for the winners list."""
    import numpy as np

    got = {name: values[cell] for name, values in days.items()}
    stamp = (np.arange(len(got["net"])) + FIRST) * DAY_MS
    use = (got["trades"] > 0) & (stamp >= start_ms) & (stamp < stop_ms) & (got["known"] < stop_ms)
    week, month = stamp[use] // evidence.WEEK_MS, stamp[use].astype("datetime64[ms]").astype("datetime64[M]")
    if got["trades"][use].sum() < LEAST or len(np.unique(week)) < evidence.WEEKS:
        return None
    net, trades = sign * got["net"][use], got["trades"][use]
    per = lambda by: [np.bincount(np.unique(by, return_inverse=True)[1], values) for values in (net, trades)]   # noqa: E731
    sums, counts = per(month)
    counted = counts >= evidence.MONTH_LEAST
    weeks = per(week)
    return {**_chance(*weeks), **({"p_flip": _flipped(weeks[0])} if flip else {}), "months": int(counted.sum()), "months_right": int((sums[counted] > 0).sum())}


def _proven(chance, found):
    """Better than zero on the last two years by more than luck, with every idea that reached them counted."""
    return (chance is not None and chance["low"] > 0 and chance["p"] * found < evidence.Q
            and chance["months"] >= evidence.MONTHS and chance["months_right"] * 2 > chance["months"])


def learn(days, actions, deadline_ms):
    """Every idea that looked good before the last two years, tested on those two years. Nothing known at or after deadline_ms
    is read, and nothing of the two years where the ideas are found."""
    freeze = deadline_ms - PROOF_WEEKS * evidence.WEEK_MS
    discovery = days.get("discovery", days)
    specs, tried, found = {spec["strategy"]: spec for spec in actions}, 0, []
    for kind, source, sign in (("skip", "own", -1), ("exit", OTHER_EXIT, 1)):
        for i, name in enumerate(days["names"]):
            for k, market in enumerate(MARKETS):
                first = _tested(discovery[source], sign, (i, k), 0, freeze)
                tried += first is not None
                if first and first["low"] > 0:
                    found.append((kind, source, sign, (i, k), {"kind": kind, "strategy": name, "settings_id": specs[name]["settings_id"],
                                  "regime": market, "control_exit": specs[name]["control_exit"], "found_on": first}))
    ideas = []
    for kind, source, sign, cell, idea in found:
        chance = _tested(days[source], sign, cell, freeze, deadline_ms)
        body = {**idea, "verdict": "validated" if _proven(chance, len(found)) else "insufficient", "chance": chance, "trial_count": len(found),
                "frozen_ms": freeze, "validation_ms": [freeze, deadline_ms], "available_ms": deadline_ms - 1}
        ideas.append({**body, "result_id": manifest.digest(body)})
    return {"tried": tried, "found": len(found), "proven": sum(idea["verdict"] == "validated" for idea in ideas),
            "used": sum(idea["verdict"] == "validated" and idea["kind"] == "skip" for idea in ideas), "ideas": ideas,
            "strategies": _numbers(days["own"], days["names"], deadline_ms),
            "inputs_filled": {name: round(filled / max(1, days["rows"]), 3) for name, filled in days["filled"].items()
                              if name not in ("round_action", "expected_cost_bps")}}


def winners(days, actions, deadline_ms):
    """The lines the model may learn from and trade: a strategy in one kind of market with one entry filter and one exit. The setting is
    chosen before the last two years, by the low end of its 95% range, and tested on those two years once. Without a proven line the ones
    that won in both periods are used, marked as not proven. An empty list is a valid answer: then nothing trades."""
    freeze, ids = deadline_ms - PROOF_WEEKS * evidence.WEEK_MS, {spec["strategy"]: spec["settings_id"] for spec in actions}
    rows, tested, sums = [], 0, lambda got: {key: got[key] for key in ("net", "trades", "known")}
    for name, early in days.get("discovery", days)["settings"].items():
        for k, market in enumerate(MARKETS):
            before = [_tested(sums(early), 1, (j, k), 0, freeze, flip=True) for j in range(len(early["tried"]))]
            tested += sum(got is not None for got in before)
            j = max((j for j, got in enumerate(before) if got), key=lambda j: before[j]["low"], default=None)
            if j is None:
                rows.append({"strategy": name, "regime": market, "why": FEW})
                continue
            parameters, exit_id = early["tried"][j]
            rows.append({"strategy": name, "regime": market, "parameters": parameters, "exit": exit_id, "before": before[j],
                         "last": _tested(sums(days["settings"][name]), 1, (j, k), freeze, deadline_ms, flip=True)})
    won = lambda row: row["before"]["low"] > 0 and row["before"]["p_flip"] < .025   # noqa: E731  one side of the same 95%
    found = sum("before" in row and won(row) for row in rows)
    for row in rows:
        if "why" not in row:
            row["why"] = (LUCK if not won(row) else PROVEN if _proven(row["last"], found) and row["last"]["p_flip"] * found < evidence.Q else
                          TWICE if row["last"] and row["last"]["mean"] > 0 else LOST)
    best = PROVEN if any(row["why"] == PROVEN for row in rows) else TWICE
    listed = []
    for row in rows:
        if row["why"] == best:
            body = {**row, "settings_id": ids[row["strategy"]], "proven": best == PROVEN, "available_ms": deadline_ms - 1}
            listed.append({**body, "result_id": manifest.digest(body)})
    return {"settings": sum(len(got["tried"]) for got in days["settings"].values()), "tested": tested, "found": found, "list": listed,
            "lines": rows, "frozen_ms": freeze, "validation_ms": [freeze, deadline_ms]}


def setting_said(row):
    """One setting in words, for the page."""
    from engine.learning.strategy_registry import OI_FALL

    p = row["parameters"]
    words = ([f"minute range at least {p['min_range_bps']:g} bps"] if p["min_range_bps"] else []) + (
        [f"minute range at most {p['max_range_bps']:g} bps"] if p["max_range_bps"] is not None else []) + (
        [f"minute volume at least ${p['min_dollar_volume']:,.0f}"] if p["min_dollar_volume"] else []) + (
        [f"open interest fell at least {p[OI_FALL]:g}% in an hour"] if p.get(OI_FALL) else [])
    if row["exit"].startswith("b443"):   # the setting is in the name of its exit (new_rules.exit_of)
        return f"{row['exit'].partition(':')[2].replace(':', ', ') or 'start values'}, own exit"
    return f"{', '.join(words) or 'every signal'}, exit {row['exit']}"


def line_said(row):
    return f"{row['strategy']} when the market is {row['regime']}, {setting_said(row)}"


def model_said(policy, stop_limit=None):
    """What a model with a winners list can really trade, for the places where the owner chooses and starts it. {}: a model without a list.
    stop_limit: Live's own, a share of the price; None: it could not be read."""
    if "winners" not in policy:
        return {}
    listed = policy["winners"]["list"]
    warnings = (["WARNING: this model comes from a research round with estimated costs."] if policy.get("research") else []) + (
        [f"WARNING: its winners list is not proven. {UNPROVEN}"] if listed and not listed[0]["proven"] else []) + (
        [f"Live refuses a stop wider than its own limit{f' of {stop_limit * 100:.4g}%' if stop_limit else ''}, "
         "so these lines may trade less than in Training or not at all."] if listed else [])
    return {"lines": [line_said(row) for row in listed], **({"warning": " ".join(warnings)} if warnings else {})}


def winners_said(got):
    """The winners list and why each other strategy is not on it, line by line, for the page."""
    listed, reached = got["list"], {}
    for row in got["lines"]:
        reached.setdefault(row["strategy"], set()).add(row["why"])
    proven = sum(row["why"] == PROVEN for row in got["lines"])
    said = [f"Winners list: {got['settings']:,} settings of {len(reached)} strategies tried in {len(MARKETS)} kinds of market, {got['tested']:,} had enough trades. "
            f"{got['found']} lines earned beyond luck in the years before, {proven} of them again in the last two years. "
            f"The model learns only from the trades on the list and trades only those. {NO_VOLUME}"]
    if not listed:
        said.append("The winners list is empty, so this model takes no trades.")
    elif not listed[0]["proven"]:
        said.append(f"No line is proven. {UNPROVEN}")
    said += [f"On the list, {row['why']}: {line_said(row)}. After costs {row['before']['mean']:+.1f} bps a trade in "
             f"{row['before']['n']:,} trades of the years before and {row['last']['mean']:+.1f} in {row['last']['n']:,} of the last two years." for row in listed[:20]]
    if len(listed) > 20:
        said.append(f"And {len(listed) - 20} more lines.")
    others = {}
    for name in reached.keys() - {row["strategy"] for row in listed}:   # the furthest it came in any market
        others.setdefault(next(why for why in (TWICE, LOST, LUCK, FEW) if why in reached[name]), []).append(name)
    return said + [f"Not on the list, {why}: {', '.join(sorted(names)[i:i + 20])}." for why, names in sorted(others.items()) for i in range(0, len(names), 20)]


def obeyed(learned):
    """The lessons a model may act on: staying out. Another exit is only shown."""
    return [idea for idea in learned["ideas"] if idea["verdict"] == "validated" and idea["kind"] == "skip"]


def _numbers(own, names, deadline_ms):
    """Per strategy and market what all signals of the old years made after the round's costs, for the page."""
    import numpy as np

    use = (own["known"] < deadline_ms) & (np.arange(own["net"].shape[2]) + FIRST < deadline_ms // DAY_MS)
    net, trades, won = ((own[name] * use).sum(axis=2) for name in ("net", "trades", "won"))
    said = lambda n, t, w: {"trades": int(t), "net_bps": round(float(n), 1), "won": int(w)}   # noqa: E731
    return {name: {**said(net[i].sum(), trades[i].sum(), won[i].sum()),
                   "markets": {market: said(net[i, k], trades[i, k], won[i, k]) for k, market in enumerate(MARKETS)}}
            for i, name in enumerate(names)}
