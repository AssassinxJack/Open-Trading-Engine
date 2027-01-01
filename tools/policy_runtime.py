"""Run the shared inference of a frozen Training candidate (logs/training/demo_candidates.json), for the paper lab.

Training-free: it reads only the candidate's own byte-pinned artifacts and the inputs the lab supplies at the decision.
and decisions reuse their own Training rules (adaptive_exit.choose/situation/group, inposition's model and
margin), and the selector's scores come from the same LightGBM file the Training round froze. Nothing here trades,
sizes, sets a stop or reads a key: paper lab executes the decisions with its own fills, limits and base stops.

  load(root, candidate)                    every artifact's byte sha256 checked, else ValueError (nothing runs)
  entry(bundle, signals)                   one decision moment: per signal trade or no trade, and the exit
  b128_exit(policy, strategy, coin, inputs)
  b166_check(bundle, opens, highs, lows, closes, side, strategy)   in position: leave or hold at a check minute
  features_at(opens, highs, lows, closes, side, strategy)          the as-of feature row (closed bars only)"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SELECTOR_KINDS = ("selector", "selector_b128", "selector_b166")
CHECK_MIN, CAP_MIN = 15, 360   # tools/inposition.py: a check every 15 minutes in the first 6 hours


def _text(body: bytes) -> str:
    """A model file's text as LightGBM reads it: its byte offsets count LF line ends, and a file written on Windows
    (Path.write_text) has CRLF. The byte hash is checked first, on the bytes as pinned."""
    return body.decode("utf-8").replace("\r\n", "\n")


def decode_candidate(candidate: Dict[str, Any], artifact_bytes_by_role: Dict[str, bytes]) -> Dict[str, Any]:
    """Pure: the candidate's runtime from its artifacts' bytes (no file is read). Every role the candidate pins must be
    given and match its byte sha256 (candidate["artifacts"], the same as definition.artifact_hashes), else ValueError:
    nothing runs."""
    blobs = {}
    for a in candidate.get("artifacts") or []:
        body = artifact_bytes_by_role.get(a["role"])
        if body is None or hashlib.sha256(body).hexdigest() != a["sha256"]:
            raise ValueError(f"{candidate.get('id')}: {a['role']} {a['path']} is not the frozen artifact")
        blobs[a["role"]] = body
    bundle = {"candidate": candidate, "predict": None, "b128": None, "b166": None, "descriptor": None}
    if "descriptor" in blobs:
        bundle["descriptor"] = json.loads(blobs["descriptor"].decode("utf-8"))
    if candidate["kind"] in SELECTOR_KINDS:
        import lightgbm as lgb   # the same LightGBM text walk_forward._saved_predictor reads from the file
        bundle["predict"] = lgb.Booster(model_str=_text(blobs["model"])).predict
    if "b128" in blobs:
        bundle["b128"] = json.loads(blobs["b128"].decode("utf-8"))
    if "b166_meta" in blobs:
        bundle["b166"] = (json.loads(blobs["b166_meta"].decode("utf-8")), _text(blobs["b166_model"]))
    return bundle


def load(root: Path, candidate: Dict[str, Any]) -> Dict[str, Any]:
    """decode_candidate with the bytes read from root (a missing file counts as a changed one)."""
    blobs = {}
    for a in candidate.get("artifacts") or []:
        path = Path(root) / a["path"]
        if path.is_file():
            blobs[a["role"]] = path.read_bytes()
    return decode_candidate(candidate, blobs)


def reachable_exits(bundle: Dict[str, Any]) -> List[str]:
    """Every exit this candidate can choose (the lab admits it only if it runs each one exactly)."""
    return list(bundle["candidate"]["reachable_exits"])


def required_inputs(bundle: Dict[str, Any]) -> List[str]:
    """The causal live inputs the lab must supply at a decision (None/NaN = unknown, as Training's unknown)."""
    return list(bundle["candidate"]["inputs"])


def _value(v) -> float:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else float("nan")


def _group(coin: str) -> int:
    """strategy_selector.load's coin group: 0 BTC, 1 ETH, 2 every other coin."""
    return 0 if coin.startswith("BTC") else 1 if coin.startswith("ETH") else 2


def b128_exit(policy: Dict[str, Any], strategy: str, coin: str, inputs: Dict[str, Any]) -> str:
    """Exit for one decision, from what is known at it (strategy_selector.adaptive_choice's cell)."""
    import adaptive_exit
    trend = _value(inputs.get("btc_30d_pct")) * _value(inputs.get("side"))
    return adaptive_exit.exit_id(policy, strategy, adaptive_exit.situation(trend, _value(inputs.get("btc_wild"))),
                                 adaptive_exit.group(coin))


def _matches(definition: Dict[str, Any], strategy: str, inputs: Dict[str, Any], coin: str = "") -> bool:
    """A definition on one signal, as strategy_selector.matches: every filter needs a finite input. its
    situation and coin-group cuts too, from inputs known at the decision (adaptive_exit.situation and group, the
    same thresholds and names as Training's context codes)."""
    import adaptive_exit
    if definition.get("strategy") != strategy:
        return False
    situation = definition.get("situation") or "all markets"
    if situation != "all markets" and adaptive_exit.situation(
            _value(inputs.get("btc_30d_pct")) * _value(inputs.get("side")), _value(inputs.get("btc_wild"))) != situation:
        return False
    coins = definition.get("coins") or "all coins"
    if coins != "all coins" and adaptive_exit.GROUPS[_group(coin)] != coins:
        return False
    for name, side, cut in definition.get("filters") or []:
        v = _value(inputs.get(name))
        if not math.isfinite(v) or not ((v < cut) if side == "top" else (v > cut)):
            return False
    return True


def _scores(bundle: Dict[str, Any], signal: Dict[str, Any]) -> List[tuple]:
    """(score bps, exit) per choice of one signal, as strategy_selector.choices + features: every base exit, then each
    frozen discovery whose definition matches, with its own strategy code and exit."""
    c = bundle["candidate"]
    names, strategies, variants = c["feature_names"], c["strategies"], c["variants"]
    causal = names[:-2]   # the model's causal inputs, then exit_variant and coin_group
    row = [_value(signal["inputs"].get(n)) for n in causal]
    row[causal.index("strategy")] = float(strategies.index(signal["strategy"]))
    out, x = [], []
    for k, v in enumerate(variants):
        x.append([*row, float(k), float(_group(signal["coin"]))])
        out.append(v)
    for i, d in enumerate((bundle["descriptor"] or {}).get("discoveries") or [], len(strategies)):
        if _matches(d, signal["strategy"], signal["inputs"], signal["coin"]):
            mine = list(row)
            mine[causal.index("strategy")] = float(i)
            x.append([*mine, float(variants.index(d["exit_rule"])), float(_group(signal["coin"]))])
            out.append(d["exit_rule"])
    pred = bundle["predict"](np.asarray(x, dtype=np.float32))
    return list(zip((float(p) for p in pred), out))


def entry(bundle: Dict[str, Any], signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per signal of one decision moment: trade or no trade, and the exit (see the module text). The lab applies its
    limits (one position per coin, its cap), its fills and costs and the base stops."""
    c, out = bundle["candidate"], []
    for s in signals:
        d = {"coin": s["coin"], "strategy": s["strategy"], "action": "no trade", "exit": None, "score_bps": None,
             "margin_bps": c.get("margin_bps"), "why": ""}
        kind = c["kind"]
        if c.get("universe") is not None and s["strategy"] not in c["universe"]:
            d["why"] = "outside its universe"
        elif any(not math.isfinite(_value(s["inputs"].get(n))) for n in c.get("domain") or ()):
            d["why"] = "a B128 cell input is unknown: no trade (Training's domain for this candidate)"
        elif kind in SELECTOR_KINDS:
            if s["strategy"] not in c["strategies"]:
                d["why"] = "a strategy the selector does not know"
            else:
                scored = _scores(bundle, s)
                if kind == "selector_b128":
                    want = b128_exit(bundle["b128"], s["strategy"], s["coin"], s["inputs"])
                    scored = [t for t in scored[:len(c["variants"])] if t[1] == want]
                score, exit_ = max(scored, key=lambda t: t[0])
                d["score_bps"] = score
                if score - float(c["margin_bps"]) > 0:
                    d.update(action="trade", exit=exit_, why="predicted net above the frozen margin")
                else:
                    d["why"] = "no choice above the frozen margin: no trade"
        elif kind == "b128":
            if s["strategy"] == c["strategy"]:
                d.update(action="trade", exit=b128_exit(bundle["b128"], s["strategy"], s["coin"], s["inputs"]),
                         why="every signal of its strategy, B128's exit")
        elif kind == "b131":
            if _matches(c["definition"], s["strategy"], s["inputs"], s["coin"]):
                d.update(action="trade", exit=c["exit_variant"], why="its frozen filters hold")
        elif kind == "variant":
            if s["strategy"] == c["strategy"]:
                d.update(action="trade", exit=c["exit_variant"], why="every signal of its strategy, its exit")
        out.append(d)
    return out


def features_at(opens, highs, lows, closes, side: int, strategy: int, entry_px: Optional[float] = None) -> np.ndarray:
    """The feature row after m = len(closes) CLOSED 1m bars from the entry bar (inposition.check_rows' row for that
    check): minutes, return, MFE, MAE, give-back, mean range of the last 30 bars, the last 5 bars' slope, strategy, side.
    entry_px: the actual fill when the lab fills inside a minute (then pass only fully post-fill bars); None: the entry
    bar's open, Training's basis (the parity fixture)."""
    m = len(closes)
    px0 = float(opens[0]) if entry_px is None else float(entry_px)
    hs, ls, cs = (np.asarray(a, dtype=float) for a in (highs, lows, closes))
    d = int(side)
    best = (np.maximum.accumulate(hs) if d == 1 else np.minimum.accumulate(ls))[-1]
    worst = (np.minimum.accumulate(ls) if d == 1 else np.maximum.accumulate(hs))[-1]
    spread = np.concatenate([[0.0], np.cumsum((hs - ls) / cs)])
    ret = d * (cs[-1] / px0 - 1) * 1e4
    mfe = max(0.0, d * (best / px0 - 1) * 1e4)
    mae = max(0.0, d * (px0 - worst) / px0 * 1e4)
    width = min(30, m)
    rng = (spread[m] - spread[m - width]) / width * 1e4
    back = min(5, m - 1)
    slope = d * (cs[-1] / cs[-1 - back] - 1) * 1e4 if back else 0.0
    return np.asarray([[m, ret, mfe, mae, mfe - ret, rng, slope, strategy, d]], dtype=np.float32)


def b166_check(bundle: Dict[str, Any], opens, highs, lows, closes, side: int, strategy: str,
               entry_px: Optional[float] = None) -> Dict[str, Any]:
    """In position on the base exit (cow_milker), after the lab's base stop, target and time checks for this minute: leave
    now (at the next bar's open) or hold. Only a check minute acts; an abstaining version always holds; it can only end a
    trade earlier, never loosen a stop."""
    meta, text = bundle["b166"]
    m = len(closes)
    margin = None if meta.get("abstains") else float(meta["margin"])
    out = {"action": "hold", "pred_bps": None, "margin_bps": margin, "why": ""}
    if m < CHECK_MIN or m % CHECK_MIN or m > CAP_MIN:
        out["why"] = f"minute {m} is not a check minute (every {CHECK_MIN} up to {CAP_MIN})"
        return out
    import lightgbm as lgb
    codes = bundle["candidate"]["strategies"]
    pred = float(lgb.Booster(model_str=text).predict(
        features_at(opens, highs, lows, closes, side, codes.index(strategy) if strategy in codes else -1, entry_px))[0])
    out["pred_bps"] = pred
    if margin is None:
        out["why"] = "this version abstains: it never leaves"
    elif pred > margin:
        out.update(action="leave", why="predicted gain of leaving now above the frozen margin")
    else:
        out["why"] = "predicted gain below the frozen margin"
    return out
