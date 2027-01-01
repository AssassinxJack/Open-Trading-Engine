"""Prioritize matured, comparable entry experiments and reserve exploration."""

import math
from collections import Counter

from tools import evidence, manifest


def candidate_id(setting):
    return manifest.digest({k: setting[k] for k in ("strategy", "parameters", "exit")})


def eligible(train, cutoff_ms, before_ms, *, code, context, basis=None, references=None):
    """Prior validation only. Exclude overlapping, unfinished, foreign-code and future evidence."""
    if basis is None or references is None:
        return []
    rows = (r for r in evidence.read(train) if 0 < (r.get("at_ms") or 0) < cutoff_ms)
    return [
        r for r in evidence.newest(rows)
        if r.get("what") == "round entry tuning"
        and r.get("tuning_state") in ("measured", "rejected")
        and r.get("code_hash") == code and r.get("context") == context
        and r.get("cost_column") == "sim"
        and (version := r.get("input_versions") or {}).get("comparison_basis") == basis
        and r.get("family") in references
        and references.get(r.get("family")) == r.get("compared_to") == version.get("reference")
        and isinstance(window := r.get("data_window"), list) and len(window) == 2
        and all(type(ms) is int for ms in window) and 0 < window[0] < window[1] <= min(before_ms, r["at_ms"])
        and isinstance(r.get("p"), (int, float)) and 0 <= r["p"] <= 1
        and isinstance(r.get("range_low_bps"), (int, float)) and math.isfinite(r["range_low_bps"])
    ]


def order(options, prior, budget):
    """Fill at most one comparison per family first, then reserve every fourth slot for exploration."""
    history = {}
    counts = Counter()
    for row in prior:
        cid = row["candidate_id"]
        counts[cid] += 1
        if cid not in history or row["at_ms"] > history[cid]["at_ms"]:
            history[cid] = row
    remaining = list(options)
    selected, covered = [], set()
    for index in range(min(len(remaining), budget)):
        available = [p for p in remaining if p["strategy"] not in covered] or remaining
        explore = index % 4 == 0

        def rank(p):
            cid = candidate_id(p)
            row = history.get(cid)
            if explore:
                return counts[cid], cid
            # Lower confidence bound on weekly gain against the same fixed reference.
            return -(row["range_low_bps"] if row else 0), counts[cid], cid

        option = min(available, key=rank)
        remaining.remove(option)
        covered.add(option["strategy"])
        row = history.get(candidate_id(option))
        selected.append({**option, "priority": "exploration" if explore else "prior evidence" if row else "cold start",
                         "prior": {"id": row["id"], "label": row["tuning_state"], "lower_bps": row["range_low_bps"]} if row else None})
    return selected
