"""The automatic cycle's round summary and its paired Demo offers.

At the end of every round (auto_train.py, after the ledger) it writes one block into the round's report
(leerronde_*.txt) and logs/training/cycle.json / cycle.txt:

  tested    every evidence-ledger look this round wrote, with its verdict: proven (credible positive), rejected
            (credible negative) or not enough evidence (anything else, exploratory lines included)
  offered   what went to Demo. Only a credible positive result is ever offered, and only through B179's existing
            admission (paper_lab.admit), frozen and exploratory, as a B196 pair: the winner beside a CONTROL that takes
            the same entries with the exit it beat, so Demo judges each offered version against its own control on
            the same trades. Never to Live: nothing here touches Live.
              - B128's frozen adaptive exit, only when its two formal looks on the Demo scope (the Demo account's
                strategy, every signal of it, every cell input known) are credible positive against zero AND against
                auto_bodem (the control's exit). Both arms carry the "pair" marker: the old Live path skips them;
                only B240 may consider a candidate, once refresh_eligible sets its "live_eligible".
              - every other credible winner (B242c's arms, an lgbr champion challenger) is listed as "not offered":
                not enough evidence for a Demo pair that runs the tested strategy, entry rule and input domain.
  feedback  the rows the next training learns from, actual and simulated fills in separate, labelled fields:
            B170b's matured outcome labels (simulated) and B242b's Live/Demo taken and skipped signals (simulated
            labels; actual fills only reported beside them)
  next      what starts the next round and the light jobs between rounds

A report and a hand-off only. It changes no exit, entry, size, leverage or risk value. No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402

SOURCE = "b242d"
CREDIBLE = "credible positive"
VERDICT = {"credible positive": "proven", "credible negative": "rejected"}   # anything else: not enough evidence
UNSURE = "not enough evidence"
OFFERS = "cycle_demo_candidates.json"          # read by tools/paper_lab.admit beside B179's own lists
EVIDENCE = "logs/training/cycle/evidence"      # the verdict bytes each pair is bound to, content-addressed
FOLDER = "logs/training/cycle"                 # the controls' frozen definitions
DAY_S = 86400


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def definition_id(definition: Dict[str, Any]) -> str:   # as tools/paper_experiments.definition_id
    data = json.dumps(definition, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:20]


# ---------- what the round tested ----------
def tested(train: Path, since_ms: int) -> List[Dict[str, Any]]:
    """Each ledger look written at or after since_ms (its newest form), with its verdict."""
    import evidence

    rows: Dict[str, Dict[str, Any]] = {}
    for r in evidence.read(train):
        if int(r.get("at_ms") or 0) >= since_ms:
            rows[r.get("id")] = r
    out = []
    for r in rows.values():
        label = r.get("label") or "unrecorded"
        out.append({"what": r.get("what"), "candidate": r.get("candidate_id"), "n": r.get("n_trades"),
                    "trial_id": r.get("id"), "candidate_hash": r.get("code_hash"), "control": r.get("compared_to"),
                    "data_window": r.get("data_window"), "cost_column": r.get("cost_column"),
                    "post_freeze": r.get("post_freeze"), "exploratory": bool(r.get("exploratory")),
                    "exam_sat": bool(r.get("exam_sat")), "look_count": r.get("look_count"), "q": r.get("q"),
                    "mean_bps": r.get("mean_bps"), "unit": r.get("unit") or "bps",   # a paper line's mean is $
                    "label": label, "verdict": VERDICT.get(label, UNSURE), "why": r.get("why")})
    return sorted(out, key=lambda t: (str(t["what"]), str(t["candidate"])))


# ---------- the winners and their paired Demo offers ----------
SCOPE = {"adaptive exit (frozen, after its freeze, Demo scope)": "zero",
         "adaptive exit (frozen) minus auto_bodem, Demo scope": "auto_bodem"}   # both formal looks, both credible
MAX_AGE_MS = 14 * DAY_S * 1000   # an offer list no round has confirmed for this long is expired: nothing starts


def winners(train: Path) -> tuple:
    """(B128 versions to offer, credible results not offered with why). Offered only when B128's two formal looks on the
    Demo scope (the Demo account's strategy, every signal of it, every cell input known), against zero AND against
    auto_bodem, are both credible positive now. B242c never offers: its entry rule (score cut and veto across
    strategies) is not one Demo runs, so it is not enough evidence for a Demo pair."""
    offer, not_offered = [], []
    b128 = _read(train / "adaptive_exit.json")
    version = (b128.get("frozen") or {}).get("code_hash")
    looks = {lk.get("what"): lk for lk in b128.get("looks") or []
             if lk.get("formal") and lk.get("code_hash") == version and lk.get("what") in SCOPE}
    if version and len(looks) == len(SCOPE) and all(lk.get("label") == CREDIBLE for lk in looks.values()):
        offer.append({"test": "B128 adaptive exit (frozen), Demo scope, vs zero and vs auto_bodem", "version": version,
                      "control_exit": "auto_bodem", "strategy": (b128.get("demo_account") or {}).get("strategy"),
                      "receipts": sorted(lk["id"] for lk in looks.values())})
    elif (b128.get("exit_at_entry") or {}).get("answer") == "proven":
        not_offered.append({"test": "B128 adaptive exit", "why": f"{UNSURE}: no credible positive formal looks on the "
                            "Demo scope against zero and against auto_bodem"})
    for c in _read(train / "factorial.json").get("comparisons") or []:
        if c.get("label") == CREDIBLE:
            not_offered.append({"test": f"B242c {c.get('arm')}", "why": f"{UNSURE}: Demo cannot run the tested entry "
                                "rule (the score cut and champion veto across strategies), so no matching pair exists"})
    return offer, not_offered


def evidence_ok(root: Path, ref: Dict[str, Any], link: Optional[Dict[str, Any]] = None,
                arms: Optional[Dict[str, Dict[str, Any]]] = None, now_ms: Optional[int] = None) -> bool:
    """paper_lab's admission check for a B242d pair, before either arm starts: the stored verdict bytes are intact; each
    ledger receipt it names is, in its newest line, a formal credible positive look of that exact version; the pair is
    on the current offer list, which a round confirmed within MAX_AGE_MS (else expired or superseded); and (with arms)
    the candidate is that frozen version and the control takes the same entries with the exit it beat."""
    from tools import evidence, paper_experiments

    try:
        digest, relative = ref["sha256"], ref["path"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest) or relative != f"{EVIDENCE}/{digest[:20]}.json":
            return False
        data = paper_experiments.artifact_path(Path(root), relative, (EVIDENCE,)).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            return False
        v = json.loads(data)
        if v.get("source") == RESEARCH_SOURCE:   # a research-only pair
            return _research_ok(root, v, link, arms)
        if v.get("source") != SOURCE or v.get("label") != CREDIBLE or len(v.get("receipts") or ()) != len(SCOPE):
            return False
        newest = {r.get("id"): r for r in evidence.read(Path(root) / "logs" / "training")}
        if any((newest.get(i) or {}).get("label") != CREDIBLE or newest[i].get("exploratory")
               or newest[i].get("code_hash") != v["version"] for i in v["receipts"]):
            return False
        if link is None:
            return True
        index = _read(Path(root) / "logs" / "training" / OFFERS)
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        if (now - int(index.get("made_ms") or 0) > MAX_AGE_MS or link.get("pair_id") not in
                {((r.get("definition") or {}).get("pair") or {}).get("pair_id") for r in index.get("candidates") or []}):
            return False
        if link.get("source") != SOURCE or link.get("version") != v["version"] or link.get("candidate") != v["version"]:
            return False
        if arms is None:
            return True
        cand, ctrl = arms["candidate"], arms["control"]
        return (cand.get("policy_hash") == v["version"] and cand.get("strategy") == v["strategy"]
                and cand.get("pair") and ctrl.get("pair")
                and ctrl.get("kind") == "variant" and ctrl.get("exit_variant") == v["control_exit"]
                and ctrl.get("policy_hash") == link.get("control")
                and all(cand.get(k) == ctrl.get(k) for k in ("strategy", "signal_recipe", "position_limit", "domain")))
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _research_ok(root: Path, v: Dict[str, Any], link: Optional[Dict[str, Any]],
                 arms: Optional[Dict[str, Dict[str, Any]]]) -> bool:
    """Admitted for research (parity receipt), bound to this exact pair, both arms research-only, matched budget;
    with arms (at the pair's start) still eligible: receipt unchanged, not superseded, not rejected now."""
    if v.get("label") != ADMITTED:
        return False
    if link is None:
        return True
    if link.get("source") != RESEARCH_SOURCE or any(link.get(k) != v.get(k) for k in ("version", "candidate", "control")):
        return False
    if arms is None:
        return True
    cand, ctrl = arms["candidate"], arms["control"]
    return (cand.get("research") is True and ctrl.get("research") is True and cand.get("policy_hash") == v["candidate"]
            and ctrl.get("policy_hash") == v["control"] and cand.get("position_limit") == ctrl.get("position_limit")
            and still_ok(root, v))


def exit_recipe(name: str) -> Dict[str, Any]:
    """The exit's whole risk settings as the outcome table replayed it (as strategy_selector.exit_recipes)."""
    import outcomes

    return json.loads(json.dumps(outcomes.rules()[name], sort_keys=True, default=str))


def pair(root: Path, base: Dict[str, Any], win: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The candidate (the selector's own frozen B128 entry, bound to the pair) and its control (same entries, the exit
    it beat), both frozen with the pair marker (the old Live path skips them), in B179's candidate form."""
    from tools.strategy_selector import PROSPECTIVE

    d = base["definition"]
    exit_name, strategy = win["control_exit"], base["strategy"]
    core = {"kind": "variant", "strategy": strategy, "exit_variant": exit_name,
            "exit_recipes": {exit_name: exit_recipe(exit_name)}, "signal_recipe": d.get("signal_recipe"),
            "position_limit": d.get("position_limit"), "inputs": d.get("inputs"), "strategies": d.get("strategies"),
            "margin_bps": None, "domain": d.get("domain"), "artifact_hashes": {}}
    control_hash = definition_id(core)
    verdict = {"source": SOURCE, "test": win["test"], "version": win["version"], "strategy": strategy,
               "control_exit": exit_name, "label": CREDIBLE, "receipts": win["receipts"]}
    body = json.dumps(verdict, sort_keys=True).encode()
    digest = hashlib.sha256(body).hexdigest()
    ref = {"path": f"{EVIDENCE}/{digest[:20]}.json", "sha256": digest}
    if not (root / ref["path"]).exists():
        atomic_write(root / ref["path"], body.decode())
    link = {"source": SOURCE, "test": win["test"], "version": win["version"], "candidate": win["version"],
            "control": control_hash, "window_ms": PROSPECTIVE, "evidence": ref}
    link["pair_id"] = definition_id(link)
    candidate_def = {**d, "pair": {**link, "arm": "candidate"}}
    control_def = {**core, "policy_hash": control_hash, "pair": {**link, "arm": "control"}}
    cid = definition_id(control_def)
    rel = f"{FOLDER}/{cid}.json"
    text = json.dumps(control_def, sort_keys=True, allow_nan=False)
    if not (root / rel).exists():
        atomic_write(root / rel, text)
    why = f"B242d paired with its control ({exit_name}, same entries): {win['test']} credible positive"
    candidate = {**base, "id": definition_id(candidate_def), "definition": candidate_def, "state": "experimental",
                 "why": why}
    control = {"id": cid, "definition": control_def, "kind": "variant", "strategy": strategy, "exit_variant": exit_name,
               "inputs": d.get("inputs"), "strategies": d.get("strategies"), "margin_bps": None, "domain": d.get("domain"),
               "reachable_exits": [exit_name], "state": "experimental", "why": why,
               "frozen_ms": int((root / rel).stat().st_mtime * 1000),   # when its definition was first written
               "artifacts": [{"role": "definition", "path": rel, "sha256": hashlib.sha256(text.encode()).hexdigest()}]}
    return [control, candidate]


def offer(root: Path, train: Path, now_ms: int) -> Dict[str, Any]:
    """Rewrites the offer list every round with the current winners only: a pair whose winner is gone is dropped, so a
    queued pair never starts (admission reads only this list); active pairs run on in Demo."""
    wins, not_offered = winners(train)
    listed = _read(train / "demo_candidates.json").get("candidates") or []
    rows, offered = [], []
    for win in wins:
        base = next((c for c in listed if isinstance(c, dict) and c.get("kind") == "b128"
                     and (c.get("definition") or {}).get("policy_hash") == win["version"]), None)
        if base is None or base.get("strategy") != win["strategy"]:
            not_offered.append({"test": win["test"], "why": f"{UNSURE}: B128 version {win['version']} on "
                                f"{win['strategy']} is not on the selector's Demo list (it lists it after its next run)"})
            continue
        made = pair(root, base, win)
        rows += made
        offered.append({"test": win["test"], "version": win["version"], "strategy": base["strategy"],
                        "control_exit": win["control_exit"], "candidate_id": made[1]["id"], "control_id": made[0]["id"],
                        "pair_id": made[1]["definition"]["pair"]["pair_id"],
                        "proof": "awaiting B179 smoke checks and two free starts (control and candidate together)"})
    research_made, research_offered, research_not = research_offer(root, train, now_ms)
    for p in research_made:
        if not any(r.get("id") == p[1]["id"] for r in rows):
            rows += p
    offers = train / OFFERS
    if rows or offers.exists():   # a parity claim alone never creates the list; a stale list is still cleared
        atomic_write(offers, json.dumps({"schema": 2, "made_ms": int(now_ms), "candidates": rows}, sort_keys=True))
    return {"offered": offered, "not_offered": not_offered, "research_offered": research_offered,
            "research_not_offered": research_not}


# ---------- B250: published strategies (B248, B249) across rounds, and their research-only Demo pairs ----------
# tools/evidence.py reads logs/training/research/<strategy_id>.json as B248 and B249 write them (see its B250 section):
# one formal look per mature calendar quarter per comparison, the window to date as an exploratory interim line.
# Research Demo: only for a result file that names a frozen B179 pair ("demo": {candidate, control}) AND has an
# independent replay-vs-paper parity receipt bound to both arms' frozen ids (PARITY/<candidate id>_<control id>.json,
# decision and fill "passed"), never for a smoke test or a rejected strategy. Rechecked when the pair starts. Research
# admission (a Demo slot to observe) is separate from promotion, and a research version never reaches Live
# (tools/paper_experiments.live_blocked).
RESEARCH_SOURCE = "b250"
ADMITTED = "research admitted"
PARITY = "logs/paper_lab/research_parity"   # written by the parity check, never by the research job


def _verdict(label: Optional[str]) -> str:
    return "exploratory (never a look)" if label == "exploratory" else VERDICT.get(label, UNSURE)


def history(train: Path) -> List[Dict[str, Any]]:
    """Per comparison (strategy@version, state, control): every round's interim look, oldest first, and every formal
    block look with its verdict now (recomputed on the whole ledger) and the one it was written with."""
    import evidence

    now = evidence.current(train)
    by: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in evidence.read(train):
        x = r.get("research")
        if isinstance(x, dict):
            by.setdefault((r.get("candidate_id"), x.get("state"), x.get("control")), []).append(r)
    out = []
    for (cand, state, control), rows in by.items():
        rows.sort(key=lambda r: r.get("at_ms") or 0)
        interim = [r for r in rows if r["research"].get("kind") == "interim"]
        blocks = {r["id"]: r for r in rows if r["research"].get("kind") == "block"}   # the newest line of each look
        out.append({"strategy": cand, "state": state, "control": control,
                    "window": (interim or rows)[-1]["research"].get("window"),
                    "rounds": [{"at_ms": r.get("at_ms"), "to": (r["research"].get("window") or [None, None])[-1],
                                "n": r.get("n_trades"), "diff_bps": r.get("mean_bps")} for r in interim],
                    "blocks": [{"block": r["research"].get("block"), "n": r.get("n_trades"), "diff_bps": r.get("mean_bps"),
                                "then": _verdict(r.get("label")),
                                "now": _verdict((now.get(i) or (r.get("label"),))[0])}
                               for i, r in sorted(blocks.items(), key=lambda kv: kv[1]["research"].get("block") or [])]})
    return sorted(out, key=lambda h: (str(h["strategy"]), str(h["state"]), h["control"] != "no trade", str(h["control"])))


def history_lines(hist: List[Dict[str, Any]]) -> List[str]:
    day = lambda ms: time.strftime("%Y-%m-%d", time.gmtime(ms / 1000)) if isinstance(ms, int) else "?"  # noqa: E731
    num = lambda v: "-" if v is None else f"{v:+.1f}"  # noqa: E731
    out = []
    for h in hist:
        w = h["window"] or [None, None]
        s = f"{h['strategy']} ({h['state']}) vs {h['control']}"
        if h["rounds"]:
            now = h["rounds"][-1]
            s += (f", {day(w[0])} to {day(now['to'])}: {now['n']} weeks, {num(now['diff_bps'])} bps/week after costs "
                  f"(interim, exploratory)")
            if len(h["rounds"]) > 1:
                was = h["rounds"][-2]
                better = (None if None in (now["diff_bps"], was["diff_bps"]) else
                          "better" if now["diff_bps"] > was["diff_bps"] else "worse" if now["diff_bps"] < was["diff_bps"]
                          else "the same")
                s += f" (previous look to {day(was['to'])}: {num(was['diff_bps'])}{'; ' + better if better else ''})"
        if h["blocks"]:
            count = {v: sum(b["now"] == v for b in h["blocks"]) for v in ("proven", "rejected")}
            s += (f"; formal looks: {len(h['blocks'])} quarters, now {count['proven']} proven, "
                  f"{count['rejected']} rejected, {len(h['blocks']) - sum(count.values())} other")
            s += "".join(f"; quarter from {day((b['block'] or [None])[0])} now {b['now']} (was {b['then']})"
                         for b in h["blocks"] if b["now"] != b["then"])
        out.append(s)
    return out


def _rejected(train: Path) -> set:
    """The research versions with a credible negative look NOW (on the whole ledger, after the correction)."""
    import evidence

    now = evidence.current(train)
    return {r.get("candidate_id") for r in evidence.newest(evidence.read(train))
            if isinstance(r.get("research"), dict) and (now.get(r.get("id")) or ("",))[0] == "credible negative"}


def receipt(root: Path, demo: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """The independent parity receipt bound to both frozen arms (their definition ids), decision and fill passed; None
    when it is missing or says otherwise. A parity field in the result file itself is never read."""
    try:
        cid, kid = demo["candidate"]["id"], demo["control"]["id"]
        if not all(isinstance(x, str) and re.fullmatch(r"[a-f0-9]{20}", x) for x in (cid, kid)):
            return None
        rel = f"{PARITY}/{cid}_{kid}.json"
        data = (Path(root) / rel).read_bytes()
        got = json.loads(data)
        if (got.get("candidate_id"), got.get("control_id"), got.get("decision"), got.get("fill")) == (cid, kid, "passed",
                                                                                                    "passed"):
            return {"path": rel, "sha256": hashlib.sha256(data).hexdigest()}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        pass
    return None


def still_ok(root: Path, v: Dict[str, Any]) -> bool:
    """At the pair's start: its receipt unchanged, the strategy file still on this version (not superseded) and no look
    of it a credible negative now."""
    import evidence

    train = Path(root) / "logs" / "training"
    rec = v.get("receipt") or {}
    try:
        if not re.fullmatch(re.escape(PARITY) + r"/[a-f0-9]{20}_[a-f0-9]{20}\.json", rec["path"]):
            return False
        if hashlib.sha256((Path(root) / rec["path"]).read_bytes()).hexdigest() != rec["sha256"]:
            return False
    except (OSError, KeyError, TypeError):
        return False
    doc, _ = evidence.research_doc(train / evidence.RESEARCH / f"{v.get('strategy_id')}.json")
    return doc is not None and doc["version"] == v.get("raw_version") and v.get("version") not in _rejected(train)


def research_offer(root: Path, train: Path, now_ms: int) -> tuple:
    """([control, candidate] pairs to add to OFFERS, offered, not offered with why) for the research results."""
    import evidence
    from tools import paper_experiments as pe

    made, offered, not_offered = [], [], []
    rejected = _rejected(train)
    for path in sorted((train / evidence.RESEARCH).glob("*.json")):
        doc, _ = evidence.research_doc(path)
        if doc is None:
            continue   # named in the summary's problems
        version = f"{doc['strategy_id']}@{doc['version']}"
        demo = doc.get("demo") if isinstance(doc.get("demo"), dict) else {}
        try:
            arms = {arm: pe.candidate_record(demo[arm]) for arm in ("candidate", "control")} if demo else None
        except (KeyError, TypeError, ValueError):
            arms = False
        rec = receipt(root, demo) if arms else None
        why = ("no paper-runnable version (replay/shadow only)" if not demo
               else "a subset smoke test is never admitted" if doc["state"] == evidence.SMOKE
               else "its Demo candidate or control is not a valid frozen B179 candidate" if not arms
               else "no independent replay-vs-paper decision and fill parity receipt for both frozen arms" if not rec
               else "rejected in the ledger (credible negative)" if version in rejected
               else "the arms' risk budgets differ (position limit)"
               if arms["candidate"]["definition"].get("position_limit") != arms["control"]["definition"].get("position_limit")
               else "a frozen policy hash is missing" if not all(a["policy_hash"] for a in arms.values()) else None)
        if why:
            not_offered.append({"test": version, "why": f"research Demo not offered: {why}"})
            continue
        p = research_pair(root, doc, demo, rec)
        made.append(p)
        offered.append({"test": version, "state": doc["state"], "candidate_id": p[1]["id"], "control_id": p[0]["id"],
                        "pair_id": p[1]["definition"]["pair"]["pair_id"],
                        "proof": "research only, never Live; awaiting B179 smoke checks and two free starts"})
    return made, offered, not_offered


def research_pair(root: Path, doc: Dict[str, Any], demo: Dict[str, Any], rec: Dict[str, str]) -> List[Dict[str, Any]]:
    """Both frozen arms, marked "research": true and bound to one B250 pair (as pair() binds B242d's)."""
    from tools.strategy_selector import PROSPECTIVE

    version = f"{doc['strategy_id']}@{doc['version']}"
    hashes = {arm: demo[arm]["definition"]["policy_hash"] for arm in ("candidate", "control")}
    verdict = {"source": RESEARCH_SOURCE, "version": version, "strategy_id": doc["strategy_id"],
               "raw_version": doc["version"], "state": doc["state"], "label": ADMITTED, "receipt": rec, **hashes}
    body = json.dumps(verdict, sort_keys=True)
    digest = hashlib.sha256(body.encode()).hexdigest()
    ref = {"path": f"{EVIDENCE}/{digest[:20]}.json", "sha256": digest}
    if not (root / ref["path"]).exists():
        atomic_write(root / ref["path"], body)
    link = {"source": RESEARCH_SOURCE, "test": f"{version} research Demo", "version": version, **hashes,
            "window_ms": PROSPECTIVE, "evidence": ref}
    link["pair_id"] = definition_id(link)
    out = []
    for arm in ("control", "candidate"):
        c = demo[arm]
        d = {**c["definition"], "research": True, "pair": {**link, "arm": arm}}
        artifacts = list(c.get("artifacts") or [])
        if any(a.get("role") == "definition" for a in artifacts):   # a definition-only version pins its own bytes
            text = json.dumps(d, sort_keys=True, allow_nan=False)
            rel = f"{FOLDER}/{definition_id(d)}.json"
            if not (root / rel).exists():
                atomic_write(root / rel, text)
            artifacts = [{"role": "definition", "path": rel, "sha256": hashlib.sha256(text.encode()).hexdigest()}
                         if a.get("role") == "definition" else a for a in artifacts]
        out.append({**c, "id": definition_id(d), "definition": d, "artifacts": artifacts, "state": "experimental",
                    "why": f"B250 research only, never Live: {version} ({doc['state']}), parity receipt {rec['sha256'][:12]}"})
    return out


# A proven Demo pair winner is automatically eligible to follow.
LIVE_FLAG = "live_eligible"   # on the arm's registry record, beside "pair" (the old Live path never takes a pair arm)
_JUDGED: Dict[tuple, List[Dict[str, Any]]] = {}   # (pair id, digest of the matched rows) -> its two computed lines


def pair_receipts(root: Path, link: Dict[str, Any], cand: Dict[str, Any], report: Dict[str, Any]) -> Optional[List[str]]:
    """The pair's two formal Demo looks, once its declared window is whole and nothing blocks (pair_reports status
    "exploratory"): the candidate against zero and against its exact control, on the trades both arms entered, after
    every cost (the paper net: fees, slippage in the fills, funding). Their ledger ids, or None before then."""
    m = report.get("matched") or {}
    if report.get("status") != "exploratory" or not m.get("decisions") or not report.get("window"):
        return None
    key = (report.get("pair_id"), hashlib.sha256(json.dumps([m["decisions"], m["decision_ms"], m["net"]],
                                                            sort_keys=True).encode()).hexdigest())   # nets changed: again
    from tools import evidence
    if key not in _JUDGED:   # the bootstrap once per result
        import numpy as np
        import bootstrap
        ms = np.asarray(m["decision_ms"], dtype=np.int64)
        mine, theirs = np.asarray(m["net"]["candidate"], dtype=float), np.asarray(m["net"]["control"], dtype=float)
        lines = [evidence.line(f"B242 Demo pair {report['pair_id']}", cand["id"],
                               bootstrap.chance(ms, y, drawdown=False, block_days=7), code_hash=cand.get("policy_hash"),
                               freeze_time=cand.get("frozen_ms"), data_window=list(report["window"]), post_freeze=True,
                               cost_column="paper", compared_to=to, months=evidence.months_of(ms, y))
                 for y, to in ((mine, "zero"), (mine - theirs, f"control {link.get('control')}"))]
        _JUDGED[key] = lines
    # every refresh: the current result goes to the ledger (an identical one is skipped, a changed one updates the look)
    evidence.append(Path(root) / "logs" / "training", [dict(ln) for ln in _JUDGED[key]])
    return [ln["id"] for ln in _JUDGED[key]]


def refresh_eligible(root: Path, registry, accounts, reports, now_ms: int, log=lambda **kw: None) -> None:
    """Each B242 pair's Live eligibility for B240 (only B240's follow-one-best reads it; its own gates still apply).
    Only the candidate arm, only while its Demo pair verdict is proven with current receipts (credible positive against
    zero AND against its exact control), its offer is current (cycle.evidence_ok: not expired, not superseded, Training's
    receipts still credible) and its account still runs the exact frozen version. Anything else: not eligible. A change
    is one atomic registry write, logged; the pair view (board.json) says it."""
    from tools import evidence, paper_experiments as pe

    by_pid = {r.get("pair_id"): r for r in reports or [] if isinstance(r, dict)}
    pairs: Dict[str, Dict[str, Any]] = {}
    for rec in list(registry.latest.values()):
        link = pe.pair_link(rec)
        if link and link.get("source") == SOURCE:
            pairs.setdefault(link["pair_id"], {})[link["arm"]] = rec
    for pid, arms in pairs.items():
        report = by_pid.get(pid) or {}
        verdict, why = UNSURE, "the pair has no common, whole Demo window yet"
        current = bound = False
        if len(arms) == 2:
            cand, link = arms["candidate"], pe.pair_link(arms["candidate"])
            ids = pair_receipts(root, link, cand, report)
            if ids:
                newest = {r.get("id"): r for r in evidence.read(Path(root) / "logs" / "training")}   # after its append
                labels = [(newest.get(i) or {}).get("label") for i in ids]
                verdict = ("proven" if all(x == CREDIBLE for x in labels) else
                           "rejected" if "credible negative" in labels else UNSURE)
                why = f"Demo pair verdict {verdict} (against zero: {labels[0]}; against its control: {labels[1]})"
            current = evidence_ok(root, link.get("evidence") or {}, link, {a: r["definition"] for a, r in arms.items()},
                                  now_ms=now_ms)
            acct = next((a for a in accounts or [] if a.get("experiment_id") == cand["id"]), None) or {}
            bound = (acct.get("experiment_hash") == cand.get("policy_hash")
                     and (acct.get("experiment") or {}).get("definition") == cand.get("definition"))
        for arm, rec in arms.items():
            ok = arm == "candidate" and rec.get("status") == "active" and verdict == "proven" and current and bound
            said = ("eligible for B240 (its own gates still apply)" if ok else "not eligible: " + (
                "the control arm never is" if arm == "control" else "not active in Demo" if rec.get("status") != "active"
                else why if verdict != "proven" else "the offer is expired, superseded or its Training receipts fell"
                if not current else "Demo no longer runs the exact frozen version"))
            report.setdefault("live", {})[arm] = said
            if bool(rec.get(LIVE_FLAG)) != ok:
                registry.record(rec, rec["status"], now_ms, f"B242 Live eligibility: {said}", **{LIVE_FLAG: ok, "pair": pid})
                log(version_id=rec["id"], pair_id=pid, live_eligible=ok, reason=said)


def revoke(registry, now_ms: int, why: str) -> None:
    """When the refresh itself fails: no B242 arm stays eligible on an old verdict."""
    for rec in [r for r in registry.latest.values() if r.get(LIVE_FLAG)]:
        registry.record(rec, rec["status"], now_ms, f"B242 Live eligibility: not eligible: {why}", **{LIVE_FLAG: False})


# ---------- the rows the next training learns from ----------
def feedback(root: Path, train: Path) -> Dict[str, Any]:
    appended = _read(train / "outcome_append.json")
    metas = sorted((root / "models" / "challengers").glob("lgbr_*.json"), key=lambda f: f.stat().st_mtime)
    s = (_read(metas[-1]).get("signals") or {}) if metas else {}
    decision_feedback = _read(train / "demo_feedback.json").get("audit")
    return {"outcome_labels": {"source": "B170b outcome append", "fill": "simulated",
                               "matured": appended.get("matured_count"), "through_ms": appended.get("last_cutoff_ms"),
                               "published": bool(appended.get("selector_ready"))},
            "signals": {"source": "B242b lgbr: matured Live/Demo signals", "label_fill": "simulated",
                        "learned": s.get("learned"), "taken": s.get("taken"), "skipped": s.get("skipped"),
                        "live": s.get("live"), "demo": s.get("demo"), "said": s.get("said"),
                        "actual_fill": {"n": s.get("actual_n"), "net_bps": s.get("actual_net_bps")},
                        "simulated_fill_of_those": {"net_bps": s.get("simulated_net_bps_of_those")}},
            "decision_feedback": decision_feedback if isinstance(decision_feedback, dict) else None}


def next_trigger(now: float) -> str:
    day = lambda t: time.strftime("%a %d-%m %H:%M", time.localtime(t))  # noqa: E731
    y, m = time.gmtime(now)[:2]
    month_end = calendar.timegm((y + m // 12, m % 12 + 1, 1, 0, 0, 0))
    return (f"the next round at the latest {day(now + 7 * DAY_S)} (7 days), sooner when this month's candles are complete "
            f"(from {day(month_end)}) or the code changes. Between rounds: "
            f"a B128, B166, selector or factorial change runs "
            f"those steps alone (consumer job); Demo starts an offered pair when two starts are free")


def summary(root: Path, since_ms: int, now: Optional[float] = None) -> Dict[str, Any]:
    root = Path(root)
    now = time.time() if now is None else float(now)
    train = root / "logs" / "training"
    tests = tested(train, since_ms)
    got = {"made": time.strftime("%Y-%m-%d %H:%M", time.localtime(now)), "since_ms": int(since_ms), "tested": tests,
           **offer(root, train, int(now * 1000)), "feedback": feedback(root, train), "next": next_trigger(now)}
    count = {v: sum(t["verdict"] == v for t in tests) for v in ("proven", "rejected", UNSURE)}
    got["audit"] = {"schema": 1, "id": "round_trials", "title": "Recorded Training trial lineage", "source_s": now,
                    "status": "recorded" if tests else "wait", "source_kind": "training_ledger",
                    "reason": "Counts cover this round’s recorded ledger results.",
                    "owner": "Training", "dependency": "Screened and discarded trials require their original trial receipts",
                    "pins": {"since_ms": int(since_ms)},
                    "facts": {"recorded": {"value": len(tests), "unit": "trials"},
                              "proven": {"value": count["proven"], "unit": "trials"},
                              "rejected": {"value": count["rejected"], "unit": "trials"},
                              "inconclusive": {"value": count[UNSURE], "unit": "trials"},
                              "exploratory": {"value": sum(bool(t.get("exploratory")) for t in tests), "unit": "trials"},
                              "exam_sittings": {"value": sum(bool(t.get("exam_sat")) for t in tests), "unit": "ledger_rows"}}}
    gave = ", ".join(f"{o['test']} on {o['strategy']} vs {o['control_exit']}" for o in got["offered"]) or "nothing"
    import evidence

    got["research"] = {"lines": history_lines(history(train)), "problems": evidence.research(train)[1]}
    got["said"] = (f"Last round: {len(tests)} tests ({count['proven']} proven, {count['rejected']} rejected, "
                   f"{count[UNSURE]} not enough evidence); offered to Demo (paired): {gave}")
    if got["research_offered"]:
        got["said"] += "; research only: " + ", ".join(o["test"] for o in got["research_offered"])
    got["text"] = report(got)
    return got


def report(got: Dict[str, Any]) -> str:
    from evidence import per_trade
    lines = ["", "ROUND SUMMARY (B242d): TESTED, VERDICT, OFFERED, NEXT", "Tested this round:"]
    lines += [f"  {t['what']} [{t['candidate']}]: {t['verdict']} ({t['label']}; n={t['n']}, mean "
              f"{per_trade(t['mean_bps'], t.get('unit'))})"
              for t in got["tested"]] or ["  no ledger look this round"]
    lines.append("Offered to Demo (frozen, exploratory, each with its paired control; never Live):")
    lines += [f"  {o['test']}: B128 {o['version']} on {o['strategy']} against {o['control_exit']} on the same entries "
              f"(pair {o['pair_id']}, {o['proof']})" for o in got["offered"]] or ["  nothing: no credible positive winner "
                                                                                  "Demo can run"]
    lines += [f"  {n['test']}: {n['why']}" for n in got["not_offered"]]
    research = got.get("research") or {}
    lines.append("Published strategies (B250, research only; each look against no trade and its matched controls, "
                 "after OKX fees, slippage and funding; latest look and the one before):")
    lines += [f"  {s}" for s in research.get("lines") or []] or ["  no research result yet"]
    lines += [f"  research Demo: {o['test']} ({o['state']}, pair {o['pair_id']}, {o['proof']})"
              for o in got.get("research_offered") or []]
    lines += [f"  {n['test']}: {n['why']}" for n in got.get("research_not_offered") or []]
    lines += [f"  malformed research result, skipped: {p}" for p in research.get("problems") or []]
    f, s = got["feedback"]["outcome_labels"], got["feedback"]["signals"]
    lines += ["Fed to the next training (actual and simulated fills apart):",
              f"  outcome labels (simulated fills): {f['matured']} matured through {f['through_ms']}",
              f"  Live/Demo signals (simulated labels): {s['learned']} learned, {s['taken']} taken, {s['skipped']} "
              f"skipped{'; ' + s['said'] if s.get('said') else ''}",
              f"  of the taken ones, actual fills: n={s['actual_fill']['n']}, {s['actual_fill']['net_bps']} bps net; "
              f"simulated: {s['simulated_fill_of_those']['net_bps']} bps (reported only, never a label)",
              f"Next trigger: {got['next']}.", ""]
    return "\n".join(lines)


def run(root: Path, since_ms: int, report_path: str = "", now: Optional[float] = None) -> Dict[str, Any]:
    got = summary(root, since_ms, now)
    train = Path(root) / "logs" / "training"
    atomic_write(train / "cycle.json", json.dumps({k: v for k, v in got.items() if k != "text"}, indent=1, sort_keys=True))
    atomic_write(train / "cycle.txt", got["text"])
    if report_path and Path(report_path).exists():
        with open(report_path, "a", encoding="utf-8") as fh:
            fh.write(got["text"])
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B242d: the round's tests, verdicts, paired Demo offers and next trigger.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--since", type=int, default=0, help="the round's start (ms): its ledger looks are the ones after")
    ap.add_argument("--report", default="", help="append the block to this round report")
    a = ap.parse_args(argv)
    print(run(Path(a.root), a.since, a.report)["text"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
