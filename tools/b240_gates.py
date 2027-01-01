"""Record per-version Demo eligibility gates after reconciling evidence for the exact policy and freeze time and correcting for multiple looks."""
from __future__ import annotations

import json
import math
from pathlib import Path

from state import atomic_write
from tools import bootstrap, demo_live_shadow as shadow, evidence, paper_experiments

HOME = "logs/paper_lab/b240/live_gates"   # Never the installed logs/paper_lab/live_gates
LEDGER_DIR = "logs/paper_lab/b240"         # Own looks (evidence.LEDGER in it)
OWNED = ("b152", "forward", "b41")
RESEARCH = "logs/training/strategy_selector.json"
NO_EXAM = ("variant", "b131", "account")   # Variant, recipe, and rule-only accounts are exempt from the final exam.
RULE = "Demo evidence requires an account-wide net return above 5%, with no minimum elapsed time."
LOOK = "B229 Demo own trades"
APPROVED = ("fixed", "sim", "paper")       # after-cost columns: evidence.exam_rules costs and Demo's paper fills
ZERO = ("zero", "no trade")
LUCK = ("B240 luck test", "B240 luck test vs live mirror")
MIRROR = "live mirror"   # paper_experiments.MIRROR: Live's own decisions repeated in Demo
BENCH = f"benchmark {MIRROR}"


def _json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def training_key(root, record):
    """The research key whose frozen definition is this exact version (policy hash and freeze time), or None."""
    results = _json(Path(root) / RESEARCH).get("research_results") or {}
    keys = [k for k, r in results.items() if isinstance(r, dict) and r.get("policy_hash") == record.get("policy_hash")
            and r.get("freeze_ms") == record.get("frozen_ms")]
    return keys[0] if len(keys) == 1 else None


def ledger(root):
    """Return the newest look per ID across the Training and eligibility ledgers."""
    root = Path(root)
    return evidence.newest(evidence.read(root / "logs" / "training") + evidence.read(root / LEDGER_DIR))


NO_MINIMUM = {"weeks": 0, "months": 0}   # The chance test and monthly consistency checks have no calendar minimum.


def _credible(r, qs):
    """The look's label now, under the current many-tests correction (never its saved label), without a calendar
    minimum (NO_MINIMUM; a short span is tested on its 3-day blocks)."""
    if r.get("exploratory") or r.get("p_list") is not None or r.get("looks", 1) != 1:
        return "inconclusive"
    rules = {"min_part": 0, **(r.get("exam_rules") or {}), **NO_MINIMUM}
    return evidence.label({**r, "exam_rules": rules, "n_blocks": r.get("n_blocks") or 0}, qs.get(r.get("id")))[0]


def _same(r, record, binding, freeze=None):
    """Exactly this version: its policy hash and its freeze time, on every side. freeze: the look's
    freeze time when the look itself does not carry one (the exam: the frozen registry's)."""
    f = r.get("freeze_time") if r.get("freeze_time") is not None else freeze
    return (r.get("code_hash") is not None and r.get("code_hash") == record.get("policy_hash")
            and type(f) is int and f == binding["frozen_ms"])


def _exact(r, record, binding, asof_ms):
    """This exact version's post-freeze look on a non-empty window of unseen data (after its freeze, ending by this
    look's cutoff), after approved costs."""
    w = r.get("data_window")
    return (_same(r, record, binding) and r.get("post_freeze") is True and isinstance(w, list) and len(w) == 2
            and type(w[0]) is int and type(w[1]) is int and binding["frozen_ms"] <= w[0] < w[1] <= asof_ms
            and r.get("cost_column") in APPROVED)


def _negative(r, qs):
    """Credible negative by its saved label or by its label recomputed now: either one rejects (fail-closed)."""
    return r.get("label") == "credible negative" or (r.get("chance_ran") and _credible(r, qs) == "credible negative")


def _champions(root):
    return {f"champion {h}" for p in sorted((Path(root) / "models").glob("lightgbm_all_*.txt"))
            if (h := evidence.file_hash(p))}


def _exam_freeze(root, code_hash):
    entry = (_json(Path(root) / "models" / evidence.FROZEN).get(code_hash) or {}) if code_hash else {}
    f = entry.get("freeze_time")
    return int(f) if type(f) is int else None


def _look_line(record, binding, equity):
    """This version's own Demo look when its equity meets the configured threshold, else None."""
    if not equity or not (equity["profit_pass"] and equity["loss_pass"]):
        return None
    return evidence.line(LOOK, record["id"], {"n": equity["marks"]}, code_hash=record.get("policy_hash"),
                         freeze_time=binding["frozen_ms"], data_window=[equity["start_ms"], None], post_freeze=True,
                         cost_column="paper", compared_to="zero")


def look(root, record, binding, equity, asof_ms):
    """On record first, one look per window (a rerun updates it); open-ended, so it never supports the
    gate by itself. Returns the line or None. a normal account's two luck looks too, whenever its equity is
    certified."""
    line = _look_line(record, binding, equity)
    rows = [line] if line is not None else []
    if record.get("source") == "account" and equity:
        rows += luck_lines(root, record, binding, equity["start_ms"], asof_ms)
    if rows:
        evidence.append(Path(root) / LEDGER_DIR, rows, asof_ms)
    return line


def sign_p(wins, n):
    """Exact one-sided sign test: P(at least `wins` of n fair coin flips), 1.0 when n is 0."""
    return sum(math.comb(n, i) for i in range(wins, n + 1)) / 2 ** n if n else 1.0


def _series(trades, account, first, asof_ms, ledger):
    """([(opened_ms, net bps of its own size)] entered at or after first and closed by asof_ms, how many of the
    account's rows are unusable: no whole times, size or net, or funding not proven; never skipped)."""
    out, bad = [], 0
    for t in trades:
        if t.get("account") != account:
            continue
        opened, closed = t.get("opened_ms"), t.get("closed_ms")
        if not (type(opened) is int and type(closed) is int):
            bad += 1
            continue
        if not first <= opened <= closed <= asof_ms:
            continue
        try:
            net, size = float(t.get("net_after_funding", t.get("net"))), float(t.get("notional") or 0)
        except (TypeError, ValueError):
            bad += 1
            continue
        if not (math.isfinite(net) and math.isfinite(size) and size > 0 and paper_experiments.funding_proven(t, ledger)):
            bad += 1
            continue
        out.append((opened, net / size * 1e4))
    return out, bad


def _whole(out, trades):
    """The mirror's journal holds at least every close Demo's book counted for it."""
    try:
        books = paper_experiments.read(Path(out) / "lab.json", None) or {}
    except (OSError, ValueError):
        return False
    acct = next((a for a in books.get("accounts") or [] if a.get("name") == MIRROR), None)
    return acct is not None and sum(t.get("account") == MIRROR for t in trades) >= int(acct.get("trades") or 0)


def _sums(rows, first, size_ms):
    got = {}
    for t, x in rows:
        got[(t - first) // size_ms] = got.get((t - first) // size_ms, 0.0) + x
    return got


def luck_lines(root, record, binding, first, asof_ms):
    """The account window's two luck looks (against zero, against live mirror); a look whose data is not whole carries
    no p (the test did not run). Their ids name the window's start, so the hourly look updates them."""
    out = Path(root) / "logs" / "paper_lab"
    trades = list(paper_experiments.json_lines(out / "trades.jsonl"))
    ledger = paper_experiments.read(out / "funding_settled.json", {}) or {}
    mine, bad = _series(trades, record.get("name"), first, asof_ms, ledger)
    bench, bad_bench = _series(trades, MIRROR, first, asof_ms, ledger)
    bad_bench += 0 if _whole(out, trades) else 1
    days = bootstrap.BLOCK_DAYS if asof_ms - first >= bootstrap.SHORT_WEEKS * 7 * bootstrap.DAY_MS else bootstrap.SHORT_DAYS
    a, b = _sums(mine, first, days * bootstrap.DAY_MS), _sums(bench, first, days * bootstrap.DAY_MS)
    rows = []
    for what, diff, unusable, kw in ((LUCK[0], a, bad, {"compared_to": "zero"}),
                                     (LUCK[1], {k: a.get(k, 0.0) - b.get(k, 0.0) for k in a.keys() | b.keys()},
                                      bad or bad_bench, {"compared_to": BENCH, "arm_trades": [len(mine), len(bench)]})):
        signs = [v for v in diff.values() if v != 0]
        up = sum(v > 0 for v in signs)
        chance = None if unusable or not mine else {
            "n": len(mine) + (len(bench) if "arm_trades" in kw else 0), "blocks": len(signs), "block_days": days,
            "mean": round(sum(x for _t, x in mine) / len(mine), 4), "p": round(sign_p(up, len(signs)), 6)}
        r = evidence.line(what, record["id"], chance, code_hash=record.get("policy_hash"), freeze_time=binding["frozen_ms"],
                          data_window=[first, None], post_freeze=True, cost_column="paper", **kw)
        r.update(data_window=[first, int(asof_ms)], blocks=len(signs) if chance else 0,
                 p_worse=round(sign_p(len(signs) - up, len(signs)), 6) if chance else None)
        rows.append(r)
    return rows


def luck_ids(record, binding, first):
    """The two luck looks' ids for this account window."""
    return [evidence.line(w, record["id"], None, code_hash=record.get("policy_hash"), freeze_time=binding["frozen_ms"],
                          data_window=[first, None], post_freeze=True, cost_column="paper", compared_to=c)["id"]
            for w, c in zip(LUCK, ("zero", BENCH))]


def luck_passed(zero, mirror, qs):
    """(b152 passes, forward passes, why not): credible positive against zero after the many-tests correction, and
    not credibly worse than live mirror (the test ran and its uncorrected p_worse is not under evidence.Q)."""
    ran = lambda r: bool(r and r.get("chance_ran") and r.get("blocks"))   # noqa: E731
    q = qs.get((zero or {}).get("id"))
    if not ran(zero):
        return False, False, "the luck test against zero did not run (no usable trades, or a journal row unusable)"
    if q is None or q >= evidence.Q:
        return False, False, (f"luck test against zero: p {zero.get('p')} on {zero.get('blocks')} blocks, q {q} after the "
                              f"many-tests correction (needs q < {evidence.Q})")
    if not ran(mirror):
        return True, False, "the luck test against live mirror did not run (its journal is not whole or a row unusable)"
    if mirror.get("p_worse") is None or mirror["p_worse"] < evidence.Q:
        return True, False, f"credibly worse than live mirror (p {mirror.get('p_worse')} on {mirror.get('blocks')} blocks)"
    return True, True, None


def snapshot(root):
    """(every look on record, their q under one many-tests correction), taken once per report."""
    lines = ledger(root)
    return lines, evidence.bh(lines)


def receipts(root, record, binding, equity, asof_ms, snap=None):
    """({gate: receipt} the evidence passes, {gate: why not yet}, {gate: why rejected}). equity: _equity of the
    version's own Demo account window (its start_ms), or None when it cannot be certified. snap: snapshot taken after
    every look of this report was written; without it (one version alone) its look is written and a snapshot taken."""
    if snap is None:
        look(root, record, binding, equity, asof_ms)
        snap = snapshot(root)
    lines, qs = snap
    out, gaps, failed = {}, {}, {}
    key = training_key(root, record)
    mine = [r for r in lines if r.get("post_freeze") is True and r.get("what") != "final exam"
            and _same(r, record, binding)]
    if any(_negative(r, qs) for r in mine):
        failed["b152"] = "a formal post-freeze look of this exact version is credible negative"
    if equity is None:
        gaps["b152"] = gaps["forward"] = "the version's own Demo account history is not certified yet"
    elif not (equity["profit_pass"] and equity["loss_pass"]):
        gaps["b152"] = gaps["forward"] = (f"own Demo account {equity['net_return_pct']:.2f}% net, worst drop "
                                          f"{equity['worst_loss_from_start_pct']:.2f}% (needs >{float(shadow.PROFIT):.0%} "
                                          f"and <{float(shadow.LOSS):.0%})")
    elif record.get("source") == "account":   # The calibrated luck test, no minimum time
        first = equity["start_ms"]
        zero, mirror = (next((r for r in lines if r.get("id") == i and _exact(r, record, binding, asof_ms)), None)
                        for i in luck_ids(record, binding, first))
        b152, forward, why = luck_passed(zero, mirror, qs)
        if b152:
            out["b152"] = proof = {
                "status": "passed", "binding": binding, "evidence_id": zero["id"], "at_ms": asof_ms, "rule": RULE,
                "net_return_pct": equity["net_return_pct"], "worst_loss_from_start_pct": equity["worst_loss_from_start_pct"],
                "demo_window_ms": [first, asof_ms], "luck": {"p": zero["p"], "q": qs.get(zero["id"]), "blocks": zero["blocks"]}}
            if forward:
                out["forward"] = {**proof, "window_ms": [first, asof_ms], "against_zero": True,
                                  "against_live_mirror": "not credibly worse", "mirror_evidence_id": mirror["id"],
                                  "mirror_p_worse": mirror["p_worse"]}
        if why:
            gaps.update({"forward": why} if b152 else {"b152": why, "forward": why})
    else:
        first = equity["start_ms"]   # the evidence window's start
        line = _look_line(record, binding, equity)   # written by look() before the snapshot
        exact = [r for r in lines if r.get("what") != "final exam" and _exact(r, record, binding, asof_ms)
                 and (r.get("id") == line["id"] or (key and r.get("candidate_id") == key))]
        champions = _champions(root)
        best = {"zero": [r for r in exact if r.get("compared_to") in ZERO and _credible(r, qs) == "credible positive"],
                "champion": [r for r in exact if r.get("compared_to") in champions
                             and _credible(r, qs) == "credible positive"]}
        if not best["zero"]:
            gaps["b152"] = gaps["forward"] = ("no credible positive look against zero after the many-tests correction "
                                              f"(this look: {next((r.get('label') for r in lines if r.get('id') == line['id']), 'not in the ledger')})")
        else:
            z = best["zero"][-1]
            proof = {"status": "passed", "binding": binding, "evidence_id": z["id"], "at_ms": asof_ms,
                     "rule": RULE, "net_return_pct": equity["net_return_pct"],
                     "worst_loss_from_start_pct": equity["worst_loss_from_start_pct"],
                     "demo_window_ms": [first, asof_ms], "training_window_ms": z["data_window"]}
            out["b152"] = proof
            if best["champion"]:
                out["forward"] = {**proof, "window_ms": [first, asof_ms], "against_zero": True, "against_champion": True,
                                  "champion_evidence_id": best["champion"][-1]["id"]}
            else:
                gaps["forward"] = "no credible positive look against the champion after the many-tests correction"
    if record.get("kind") in NO_EXAM:
        out["b41"] = {"status": "not_applicable", "reason": RULE + ": variant, recipe and rule-only account versions sit no exam",
                      "binding": binding, "evidence_id": "B229 owner rule", "at_ms": binding["frozen_ms"]}
        return out, gaps, failed
    freeze = _exam_freeze(root, record.get("policy_hash"))
    sat = [r for r in lines if r.get("what") == "final exam" and r.get("exam_sat") is True and r.get("post_freeze") is True
           and _same(r, record, binding, freeze)]
    if any(_negative(r, qs) for r in sat):   # any cost column rejects (fail-closed); only approved ones support
        failed["b41"] = "the B41 final exam of this exact version is credible negative"
    exams = [r for r in sat if r.get("cost_column") in APPROVED and _credible(r, qs) == "credible positive"]
    if exams:
        e = max(exams, key=lambda r: r.get("at_ms") or 0)
        out["b41"] = {"status": "passed", "binding": binding, "evidence_id": e["id"], "at_ms": e.get("at_ms")}
    else:
        gaps["b41"] = "no B41 final exam has sat this exact model version (hash and registry freeze)"
    return out, gaps, failed


def check(gates, binding, asof_ms):
    """Receipt check (demo_live_shadow._gates) for a normal account, whose forward gate compares with
    live mirror (Live's benchmark) instead of a champion: required here, then the champion flag only satisfies the
    installed check's shape. Raises ValueError."""
    if (gates.get("forward") or {}).get("against_live_mirror") != "not credibly worse":
        raise ValueError("forward gate: no luck test against live mirror")
    shadow._gates({**gates, "forward": {**gates["forward"], "against_champion": True}}, binding, asof_ms)


def write(root, record, binding, now_ms, equity=None, asof_ms=None, snap=None):
    """The version's receipt file with this look's owned gates (others kept); returns the whole file's content."""
    path = Path(root) / HOME / f"{record['id']}.json"
    got, gaps, failed = receipts(root, record, binding, equity, now_ms if asof_ms is None else asof_ms, snap)
    body = {k: v for k, v in _json(path).items() if k not in (*OWNED, "gaps", "failed", "made_ms")}
    body.update(got, gaps=gaps, failed=failed, made_ms=int(now_ms))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(body, sort_keys=True, allow_nan=False) + "\n")
    return body
