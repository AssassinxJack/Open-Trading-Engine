"""The learning ledger. One row per thing the bot learned or tested (a rule, a model, a paper account), with every
test it went through and how far it got. Made only from what the other steps already wrote: it learns, tests and
chooses nothing itself, and nothing trades on it.

    .venv\\Scripts\\python.exe tools\\ledger.py      writes logs\\training\\ledger.json (the automatic round does it last)

The dashboard's page "Learning ledger" (/ledger) builds the same list fresh when it is opened.
Read: the newest rule test report (regeltest_*.txt), walk_forward.json, final_exam.json, bootstrap.json, logs\\checks\\checks.json
(one row per check, state "checked"), adaptation.json (B65: one row per part of the adaptation test), the models' .json files,
models\\register.json and models\\rl\\latest.json, the paper lab's board.json, and Live's closed trades and start line.
A row's state is how far it got:
  idea                   nothing tested yet
  tested                 tested, but no test could decide (too few trades)
  dropped                a test said no, and nothing passed after it
  promising              above zero after costs, but not clearly: proved needs more
  proved in replay       clearly above zero after costs on replayed trades (champion test, walk-forward)
  proved on unseen data  passed the final exam on weeks no model learned from
  proved in paper        clearly above zero after costs in the paper lab, and DAYS days or more of it
  in Live                Live trades it now
"Clearly" (CLEAR): the average result per trade minus two standard errors is still above zero, over at least ENOUGH
trades, and the chance test (B32, tools/bootstrap.py) gives p < P; the final exam has its own pass rule, plus that p.
A test that gives no spread or chance of its trades (the rule test's report, a model's own test) can only make a row
promising. A later test that fails takes a row back: proved in replay and then a paper loss is dropped.
The paper accounts' p comes from logs/training/bootstrap.json, which the automatic round writes.
No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry
from log_io import read_jsonl
from dashboard_data import _last_start  # noqa: E402  Live's newest start line, read from the end of its log
from tools.bootstrap import P  # noqa: E402

LEVELS = ("replay", "unseen", "paper")
STATE = {"replay": "proved in replay", "unseen": "proved on unseen data", "paper": "proved in paper"}
ORDER = ("in Live", "proved in paper", "proved on unseen data", "proved in replay", "promising", "tested", "dropped",
         "idea", "answered", "checked")   # checks that run by themselves (tools/checks.py): a question (U9) is
# answered once each side has enough trades; a check is just checked, green or red
ENOUGH = 50   # trades before a paper account or the walk-forward can say yes or no (as champion_test.MIN_PART)
DAYS = 14     # a paper account is proved only after this many days of running, whatever its trades say
CLEAR = 2     # standard errors the average must stay above zero by
DAY_MS = 86_400_000
STRATEGIES = ("breakout", "accel", "trend_long", "trend_short", "ema5")
# the rule test's rules in plain English (its report keeps the Dutch names)
ENGLISH = {
    "alle trades": "every trade", "alleen longs": "longs only", "alleen shorts": "shorts only",
    "tegen de massa in (de meeste accounts staan andersom)": "against the crowd (most accounts the other way)",
    "sterk tegen de massa in (minstens 3 van de 4 andersom)": "strongly against the crowd (3 of 4 the other way)",
    "zeer sterk tegen de massa in (minstens 4 van de 5)": "very strongly against the crowd (4 of 5 the other way)",
    "met de massa mee": "with the crowd",
    "met BTC mee over het laatste uur": "with BTC over the last hour", "met BTC mee over 4 uur": "with BTC over 4 hours",
    "tegen BTC in over 4 uur": "against BTC over 4 hours", "met BTC mee over 24 uur": "with BTC over 24 hours",
    "BTC-rem: geen long als BTC lager staat dan 4 uur geleden": "BTC brake: no long while BTC is lower than 4 hours ago",
    "S&P 500 van de laatste beursdag in jouw richting": "the S&P 500's last day in the trade's direction",
    "S&P 500 van de laatste beursdag tegen jouw richting": "the S&P 500's last day against the trade",
    "funding in jouw voordeel (de andere kant betaalt)": "funding in the trade's favour (the other side pays)",
    "jouw kant betaalt funding": "the trade's side pays funding",
    "open interest gestegen in 24 uur": "open interest up over 24 hours",
    "open interest gedaald in 24 uur": "open interest down over 24 hours",
    "koopdruk van het laatste uur in jouw richting": "buying pressure of the last hour in the trade's direction",
    "grote angst (Fear & Greed onder 25)": "great fear (Fear & Greed under 25)",
    "hebzucht (Fear & Greed boven 60)": "greed (Fear & Greed over 60)",
    "niet in het weekend": "not at the weekend", "alleen in het weekend": "only at the weekend",
    "geen aankondiging binnen een uur": "no US announcement within an hour",
    "tegen de massa in + BTC-rem": "against the crowd + BTC brake",
    "tegen de massa in + met BTC mee over 4 uur": "against the crowd + with BTC over 4 hours",
    "tegen de massa in + niet in het weekend": "against the crowd + not at the weekend"}
# what a rule reads, and when it looks, by a word in its name: (word, data, timing)
WORDS = (("massa", "Binance's long/short account ratio (long_short)", None),
         ("crowd", "Binance's long/short account ratio (long_short)", None),
         ("laatste uur", "BTC's candles (btc_60_bps)", "BTC over the last hour"),
         ("4 uur", "BTC's candles (btc_4h_pct)", "BTC over 4 hours"),
         ("24 uur", "BTC's candles (btc_24h_pct)", "BTC over 24 hours"),
         ("30 days", "BTC's candles (btc_30d_pct)", "BTC's trend over 30 days"),
         ("wild", "BTC's hourly candles (btc_wild)", "how wild BTC was in the last day"),
         ("S&P", "S&P 500 day closes (spx_1d_pct)", "the last US trading day"),
         ("funding", "Binance funding rate (funding_bps)", None),
         ("open interest", "Binance open interest (oi_24h_pct)", "24 hours"),
         ("koopdruk", "Binance's bought volume (buy_60)", "the last hour"),
         ("Fear", "Fear & Greed index (fear_greed)", "the day"),
         ("aankondiging", "US announcement calendar (announcements.csv)", "an hour around US news"),
         ("weekend", "the day of the week", "weekdays or weekend"),
         ("longs", "the trade's side", None), ("shorts", "the trade's side", None))
NOTES = (("massa", "engine/strategies/scanner_analyst.py"), ("crowd", "engine/strategies/scanner_analyst.py"),
         ("30 days", "engine/learning/rule_test.py"), ("trend", "engine/learning/rule_test.py"),
         ("wild", "engine/learning/rule_test.py"), ("model", "engine/learning/champion_test.py"),
         ("PPO", "engine/learning/train_agent.py"), ("rule", "engine/learning/rule_test.py"))
EXITS = {"auto_bodem": "exit auto: 1-hour, 15-min or 5-min candles, target before an earlier bottom/top",
         "atr_1u": "exit on 1-hour candles"}


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _newest(folder: Path, pattern: str) -> Optional[Path]:
    found = sorted(Path(folder).glob(pattern), key=lambda f: (f.stat().st_mtime, f.name))
    return found[-1] if found else None


def _pct(bps: Optional[float]) -> str:
    return "no trades" if bps is None else f"{bps / 100:+.2f}% per trade"


def test(name: str, level: Optional[str], passed: Optional[bool], result: str, trades: Optional[int] = None,
         when: Optional[str] = None, **more: Any) -> Dict[str, Any]:
    """One test of a row. level: which state a pass gives (None: a fact, as Live's trades); passed: None = undecided."""
    return {"test": name, "level": level, "passed": passed, "result": result, "trades": trades, "when": when, **more}


def clear(mean: Optional[float], sd: Optional[float], n: Optional[int], p: Optional[float] = None) -> bool:
    """Clearly above zero: the average minus CLEAR standard errors, over at least ENOUGH trades, and p < P."""
    return bool(mean is not None and sd is not None and n and n >= ENOUGH and mean - CLEAR * sd / math.sqrt(n) > 0
                and not_luck(p))


def not_luck(p: Optional[float]) -> bool:
    """The chance test says luck alone rarely gives this: p < P."""
    return p is not None and p < P


def _p(chance: Optional[Dict[str, Any]]) -> Optional[float]:
    return (chance or {}).get("p")


def _with_p(text: str, p: Optional[float]) -> str:
    return text if p is None else f"{text}; chance test p {p:.3f}"


def _scores(x: Optional[Dict[str, Any]], unit: str = "bps") -> str:
    """The risk scores of a chance test row (bootstrap.json) beside a result; "" without them."""
    if not x or x.get("losing_streak") is None:
        return ""
    pf, worst = x.get("profit_factor"), x.get("worst5")
    each = "-" if worst is None else f"${worst:+.2f}" if unit == "USD" else f"{worst / 100:+.2f}%"
    return (f"; profit factor {'-' if pf is None else f'{pf:.2f}'}, longest losing streak {x['losing_streak']}, "
            f"worst 5% of trades {each} each")


def _luck(root: Path, source: str) -> Dict[str, Dict[str, Any]]:
    """The chance test rows of one source (bootstrap.json, as the last automatic round wrote it), by name."""
    return {x.get("name"): x for x in _read(Path(root) / "logs" / "training" / "bootstrap.json").get("rows") or []
            if isinstance(x, dict) and x.get("source") == source}


def state(tests: List[Dict[str, Any]]) -> str:
    if any(t["test"] == "Live" for t in tests):
        return "in Live"
    says = {lv: [t["passed"] for t in tests if t["level"] == lv and t["passed"] is not None] for lv in LEVELS}
    got = "idea" if not tests else "tested"
    for lv in LEVELS:   # the furthest level passed, unless that level or a later one also said no
        if says[lv] and all(says[lv]):   # only a clear pass proves (the final exam's: its own rule and p < P)
            sure = any(t.get("clear") for t in tests if t["level"] == lv and t["passed"])
            now = STATE[lv] if sure else "promising"
            got = now if got in ("idea", "tested", "dropped") else min(got, now, key=ORDER.index)
        elif says[lv]:
            got = "dropped"
    return got


def _row(rows: Dict[str, Dict[str, Any]], key: str, **what: Any) -> Dict[str, Any]:
    r = rows.setdefault(key, {"id": key, "kind": None, "what": None, "strategy": None, "market": None, "timing": None,
                              "data": [], "notes": [], "tests": []})
    for k, v in what.items():
        if v is not None and not r.get(k):
            r[k] = v
    return r


def _notes(text: str) -> List[str]:
    return sorted({f for word, f in NOTES if word.lower() in text.lower()})


def rule_rows(train: Path, rows: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Every strategy x rule of the newest rule test report. Returns the report's name."""
    rep = _newest(train, "regeltest_*.txt")
    if rep is None:
        return None
    text = rep.read_text(encoding="utf-8", errors="replace").splitlines()
    coins = next((m.group(1) for x in text for m in [re.match(r"Munten \((\d+)\)", x)] if m), "?")
    rule = re.match(r"regeltest_(.+?)_\d{8}-\d{4}", rep.name)
    exit_rule = rule.group(1) if rule else "?"
    stat = r"(\d+)% winst, ([+-]\d+\.\d+)% per trade \((\d+)\)"
    strategy, inside = None, False
    scored = _luck(train.parent.parent, "strategy")   # every trade of each strategy in the newest table
    for line in text:
        if line.startswith("2. "):
            inside = True
            continue
        if inside and re.match(r"\d\. ", line):
            break
        if not inside:
            continue
        if re.fullmatch(r"  (\S+)\s*", line):
            strategy = line.strip()
            continue
        m = re.match(rf"    (.+?)\s+eerste deel:\s+{stat}\s+laatste deel:\s+{stat}\s+(JA|nee|te weinig trades)\s*$", line)
        if not (m and strategy):
            continue
        name, verdict = m.group(1).strip(), m.group(8)
        words = [(d, t) for w, d, t in WORDS if w in name]
        r = _row(rows, f"rule:{strategy}:{name}", kind="rule", what=f"{strategy}: {ENGLISH.get(name, name)}",
                 strategy=strategy, market=f"futures, {coins} coins (Binance, replayed)",
                 timing="; ".join([EXITS.get(exit_rule, f"exit rule {exit_rule}"), *sorted({t for _d, t in words if t})]))
        r["data"] = sorted({d for d, _t in words}) or ["the strategy's own candles"]
        r["notes"] = _notes(name)
        n1, n2 = int(m.group(4)), int(m.group(7))
        r["tests"].append(test("rule test", "replay", {"JA": True, "nee": False}.get(verdict),
                               f"first part {float(m.group(3)):+.2f}% ({n1}), last part {float(m.group(6)):+.2f}% ({n2}) "
                               "per trade after costs" + (_scores(scored.get(strategy)) if name == "alle trades" else ""), n1 + n2, time.strftime("%Y-%m-%d", time.localtime(rep.stat().st_mtime)),
                               file=rep.name))
    return rep.name


def _bands(x: Dict[str, Any], key: str = "bands") -> str:
    """A result's three score bands (0.30-0.60, 0.60+, both), when its step measured them; else nothing."""
    if not x.get(key):
        return ""
    from tools.train_all_strategies import bands_said
    return f"; {bands_said(x[key])} (Training takes 0.30 and up since B293; earlier results: 0.60 and up only)"


def model_rows(root: Path, rule: str, rows: Dict[str, Dict[str, Any]]) -> None:
    """The one model in place, its challengers, the PPO agents and the models the rounds dropped."""
    models, train = root / "models", root / "logs" / "training"
    wf, exam = _read(train / "walk_forward.json"), _read(train / "final_exam.json")
    walked = wf.get("models") or {}

    def walk(r: Dict[str, Any], kind: str) -> None:
        w = walked.get(kind)
        if w:
            n, p = int(w.get("n") or 0), _p(w.get("chance"))
            r["tests"].append(test("walk-forward", "replay", None if n < ENOUGH else (w.get("net_bps") or 0) > 0,
                                   _with_p(f"{_pct(w.get('net_bps'))}, {w.get('months_above')} of {w.get('months_tested')} "
                                           "months above zero", p) + _bands(w), n, wf.get("made"),
                                   file=f"walk_forward.json ({wf.get('table')})", p=p,
                                   clear=clear(w.get("net_bps"), w.get("sd_bps"), n, p)))

    def champion(r: Dict[str, Any], meta: Dict[str, Any], name: str) -> None:
        ct = meta.get("champion_test") or {}
        won = ct.get("won") or {}
        if not won:
            return
        beat = won[name] if name in won else won.get("breakout")
        per = ct.get("per_trade_bps") or {}
        n, p = (ct.get("n") or {}).get("challenger"), _p(ct.get("chance"))
        r["tests"].append(test("champion test", "replay", bool(beat),
                               _with_p(f"{_pct(per.get('challenger'))} against " + ", ".join(
                                   f"{k}: {'won' if v else 'lost'}" for k, v in won.items()), p) + _bands(ct), n, ct.get("made"), p=p,
                               clear=clear(per.get("challenger"), (ct.get("sd_bps") or {}).get("challenger"), n, p)))

    def sat(r: Dict[str, Any], meta: Dict[str, Any]) -> bool:
        """The final exam this model sat (B41; a challenger too since B114), if it sat it."""
        ex = meta.get("final_exam")
        if ex:
            p = _p(ex.get("chance"))
            r["tests"].append(test("final exam", "unseen", bool(ex.get("passed")),
                                   _with_p(f"{_pct(ex.get('per_trade_bps'))} against the champion's "
                                           f"{_pct(ex.get('champion_per_trade_bps'))}", p) + _bands(ex), ex.get("taken"), ex.get("made"),
                                   p=p, clear=bool(ex.get("passed")) and not_luck(p)))
        return bool(ex)

    base =dict(strategy="all", market="futures (Binance, replayed)", timing=EXITS.get(rule, f"exit rule {rule}"))
    place = models / f"lightgbm_all_{rule}.json"
    meta = _read(place)
    if meta:
        r = _row(rows, "model:one", kind="model", what="the one model (LightGBM over every strategy): takes a trade "
                 "when it expects a profit after costs", **base)
        hidden = set(meta.get("hidden_inputs") or ())
        r["data"] = [f"{len([f for f in meta.get('features') or [] if f not in hidden])} inputs the bot has live",
                     f"table {meta.get('table')}"]
        r["notes"] = _notes("model")
        own = meta.get("held_out") or {}
        if own:
            n = int(own.get("n_expected_positive") or 0)
            bps = own.get("avg_net_bps_expected_positive")
            r["tests"].append(test("own test", "replay", None if n < ENOUGH or bps is None else bps > 0,
                                   f"{_pct(bps)} on the trades it would take" + _bands(own.get("bands") or {}, "expected_positive"),
                                   n, meta.get("trained_at")))
        champion(r, meta, f"lightgbm_all_{rule}.txt")
        walk(r, "lightgbm")
        if not sat(r, meta) and exam.get("verdict") == "no candidate":
            r["tests"].append(test("final exam", "unseen", None, f"not taken: {exam.get('why')}", None, exam.get("made")))
    for kind, title in (("xgb", "XGBoost"), ("cat", "CatBoost"), ("ert", "ExtraTrees"), ("lin", "Linear baseline"),
                        ("lgbw", "LightGBM, recent weighted"), ("lgbr", "LightGBM, recent weighted + real trades")):
        meta = _read(models / "challengers" / f"{kind}_{rule}.json")
        if meta:
            r = _row(rows, f"model:{kind}", kind="model", what=f"{title}, a challenger of the one model", **base)
            r["data"], r["notes"] = [f"table {meta.get('table')}"], _notes("model")
            champion(r, meta, f"lightgbm_all_{rule}.txt")
            walk(r, kind)
            sat(r, meta)
            t = meta.get("recent_test")   # lgbr's own test against the same recipe without real trades
            if t:
                r["tests"].append(test("recent test against lgbw", "replay", t.get("beats") if "p" in t else None,
                                       t.get("said"), t.get("lgbr_taken"), None, p=t.get("p"), clear=bool(t.get("beats"))))
    run = _newest(models / "arf", f"arf_{rule}_[0-9]*.json")
    if run:
        meta = _read(run)
        r = _row(rows, "model:arf", kind="model", what="Adaptive Random Forest, a challenger that learns trade by trade",
                 **base)
        r["data"], r["notes"] = [f"table {meta.get('table')}"], _notes("model")
        champion(r, meta, f"lightgbm_all_{rule}.txt")
        walk(r, "arf")
        sat(r, meta)
    for key, v in sorted(_read(models / "rl" / "latest.json").items()):
        if not isinstance(v, dict):
            continue
        coin = v.get("coin") or key
        r = _row(rows, f"agent:{key}", kind="model", what=f"{v.get('agent') or 'PPO'} learning agent on {coin}: takes or "
                 "skips each breakout",
                 strategy="breakout", market=f"futures, {coin} (Binance, practice world)", timing=base["timing"])
        r["data"], r["notes"] = ["the breakout's own candles"], _notes("PPO")
        if v.get("check") == "failed":
            r["tests"].append(test("known-answer check", "replay", False, "the agent set-up failed it", None, v.get("made")))
        elif v.get("agent_pct") is not None:
            n = int(v.get("trades") or 0)
            r["tests"].append(test("agent test month", "replay", None if not n else bool(v.get("better")),
                                   f"test month {v.get('test_month')}: {float(v['agent_pct']):+.2f}% against take/hold "
                                   f"{float(v.get('baseline_pct') or 0):+.2f}%", n, v.get("made")))
    for m in _read(models / "register.json").get("models") or []:
        if isinstance(m, dict) and m.get("role") == "rejected":
            r = _row(rows, f"dropped:{m.get('name')}", kind="model", what=f"{m.get('kind')} {m.get('name')}", **base)
            r["data"] = [f"table {m.get('table')}"] if m.get("table") else []
            r["tests"].append(test("champion test", "replay", False, f"lost; {m.get('test')}", None, m.get("date")))


def paper_numbers(root: Path) -> List[Dict[str, Any]]:
    """Every paper account's numbers for the bar: closed trades, days running, average and its spread per trade
    since the lab kept them, B32's p and 95% drawdown (bootstrap.json, as the last automatic round found them), its
    worst drop, and ready: proved in paper, all of DAYS days or more, ENOUGH trades or more, the average minus CLEAR
    standard errors above zero and p < P. Recomputed every time: an account that falls back loses it."""
    board = _read(root / "logs" / "paper_lab" / "board.json")
    luck = _luck(root, "paper")
    out = []
    for a in board.get("accounts") or []:
        name = str(a.get("name"))
        e = a.get("earlier") or {}   # a re-admitted account is judged on all its generations, never a fresh start
        n, net = int(a.get("trades") or 0) + int(e.get("trades") or 0), float(a.get("net_closed") or 0)
        grid = name.startswith("grid") and a.get("money")   # a grid books every sell as a win; its losses sit in
        if grid:                                           # open lines: judged by its value now
            net = float(a.get("value") or 0) - float(a["money"])
        net += float(e.get("net") or 0)
        start = e.get("since_ms") or a.get("since_ms") or board.get("start_ms") or 0
        days = ((board.get("last_ms") or 0) - start) / DAY_MS
        per, old = a.get("per_trade") or {}, e.get("per_trade") or {}   # the trades closed since the lab kept their spread
        k, total, sq = (int(per.get("n") or 0) + int(old.get("n") or 0), float(per.get("sum") or 0) + float(old.get("sum") or 0),
                        float(per.get("sq") or 0) + float(old.get("sq") or 0))
        sd = math.sqrt(max(sq - total * total / k, 0.0) / (k - 1)) if k > 1 else None
        mean, p = (total / k if k else None), (luck.get(name) or {}).get("p")
        out.append({"account": a, "name": name, "trades": n, "net": net, "days": max(days, 0.0), "start": start, "k": k,
                    "mean": mean, "sd": sd, "low2se": mean - CLEAR * sd / math.sqrt(k) if mean is not None and sd else None,
                    "p": p, "drawdown95": (luck.get(name) or {}).get("drawdown95"), "worst": a.get("worst"),
                    "grid": bool(grid), "ready": n >= ENOUGH and net > 0 and days >= DAYS and clear(mean, sd, k, p),
                    "luck": luck.get(name)})   # its risk scores beside the result
    return out


# what Live's start form offers (dashboard/index.html, its Live controls) and how a paper account maps onto it
LIVE_EXIT = {"1 hour": "atr_1u", "15 min": "atr_15m"}   # the paper accounts' ATR exits (B78: 15 min too); Live's
#                                                        other choice, "auto", picks 1h/15m/5m
SWITCHES = {"smart": "the smart filter (B76)", "model": "the one model in assist (B75)"}   # on the Live page
FILTERS = (("smart", "situation filter like the smart account's"), ("crowd trend", "crowd and BTC-trend filter"),
           ("crowd", "crowd filter"), ("btc brake", "BTC brake"), ("model", "one-model veto"))


def ready(root: Path = ROOT) -> List[Dict[str, Any]]:
    """The paper accounts proved in paper (paper_numbers' bar), each with its numbers, its paper settings and what
    Live would need for them, against what Live's start form offers. The dashboard shows them as "Ready for Live"; its
    button only fills Live's start form where Live supports the setting, and never starts anything."""
    from config import LEVERAGES, STRATEGY_CHOICES
    out = []
    for x in paper_numbers(Path(root)):
        if not x["ready"]:
            continue
        a, name = x["account"], x["name"]
        strategy, lev, exit_ = a.get("strategy"), a.get("lev"), a.get("exit")
        needs, form = [], {}
        if "limit" in name:
            needs.append("needs limit orders (U10, not in Live)")
        if a.get("market") == "spot":
            needs.append("Live trades futures only, this is spot")
        if strategy in STRATEGY_CHOICES:
            form["strategy"] = strategy
        else:
            needs.append(f"Live has no {strategy} strategy (only {', '.join(STRATEGY_CHOICES)})")
        if lev in LEVERAGES:
            form["leverage"] = lev
        else:
            needs.append(f"Live has no {lev}x leverage (only {', '.join(f'{v}x' for v in LEVERAGES)})")
        if exit_ in LIVE_EXIT:
            form["exit_rule"] = LIVE_EXIT[exit_]
        else:
            needs.append(f"Live has no \"{exit_}\" exit (only auto, 1 hour or 15 min)")
        found = next(((word, what) for word, what in FILTERS if word in name), None)
        if found and found[0] in SWITCHES:
            needs.append(f"then switch on {SWITCHES[found[0]]} on the Live page")
        elif found:
            needs.append(f"Live has no {found[1]}")
        out.append({"name": name, "trades": x["trades"], "days": round(x["days"], 1), "net": round(x["net"], 2),
                    "mean": round(x["mean"], 4), "low2se": round(x["low2se"], 4), "p": x["p"],
                    "drawdown95": x["drawdown95"], "worst_pct": round(float(x["worst"] or 0) * 100, 2),
                    "settings": {"strategy": strategy, "timeframe": exit_, "exit": exit_, "leverage": lev,
                                 "market": a.get("market"), "orders": "limit" if "limit" in name else "market"},
                    "needs": needs, "form": form})
    return out


def paper_rows(root: Path, rule: str, rows: Dict[str, Dict[str, Any]]) -> None:
    """Every paper lab account, on the row of what it follows."""
    board = _read(root / "logs" / "paper_lab" / "board.json")
    numbers = {x["name"]: x for x in paper_numbers(root)}
    coins = ", ".join(board.get("coins") or []) or "?"
    links = {f"{s} fut 10x": f"rule:{s}:alle trades" for s in STRATEGIES}
    for s in STRATEGIES:
        links[f"{s} crowd 3of4 fut 10x"] = f"rule:{s}:sterk tegen de massa in (minstens 3 van de 4 andersom)"
        links[f"{s} crowd 4of5 fut 10x"] = f"rule:{s}:zeer sterk tegen de massa in (minstens 4 van de 5)"
        links[f"{s} model fut 10x"] = "model:one"
        links[f"{s} crowd trend fut 10x"] = f"idea:{s}:crowd and trend"
    links["breakout btc brake fut 10x"] = "rule:breakout:BTC-rem: geen long als BTC lager staat dan 4 uur geleden"
    feedback = {r["account"]: r for r in _read(root / "logs" / "training" / "demo_feedback.json").get("accounts") or []}
    for a in board.get("accounts") or []:
        name, s = str(a.get("name")), a.get("strategy")
        key = links.get(name, f"account:{name}")
        if key.startswith("idea:"):
            r = _row(rows, key, kind="rule", what=f"{s}: strongly against the crowd (3 of 4) and with BTC's 30-day trend",
                     strategy=s, timing="BTC's trend over 30 days (U13)")
            r["data"], r["notes"] = ["Binance's long/short account ratio (long_short)", "BTC's day candles"], _notes("trend crowd")
        r = _row(rows, key, kind="account" if key.startswith("account:") else None, what=f"paper account {name}",
                 strategy=s, market=f"{a.get('market')}, {coins} (OKX live prices, paper money)",
                 timing=f"exit {a.get('exit')}")
        x = numbers[name]
        n, net, p = x["trades"], x["net"], x["p"]
        drops = "".join(f"; {f}" for f in (   # beside the result, how far it fell
            f"worst drop {float(x['worst']) * 100:.1f}%" if x["worst"] is not None else None,
            f"95% worst drawdown in the chance test ${x['drawdown95']:.2f}" if x["drawdown95"] is not None else None) if f) \
        + _scores(x["luck"], "USD")
        said = (f"value now ${float(a.get('value') or 0):.2f} from ${float(a.get('money') or 0):.0f} ({net:+.2f}, open lines "
                f"included), {n} closed sells" if x["grid"] else
                f"${net:+.2f} over {n} closed trades ({a.get('wins') or 0} won), from $1000")   # a grid by its value
        r["tests"].append(test("paper test", "paper", None if n < ENOUGH else net > 0,
                               _with_p(f"{said} at {a.get('lev')}x, {x['days']:.0f} days running", p) + drops, n,
                               time.strftime("%Y-%m-%d", time.localtime(x["start"] / 1000)), account=name, p=p,
                               clear=x["ready"], drawdown95=x["drawdown95"], worst=x["worst"]))
        fb = feedback.get(name)   # Demo beside Training on the same period; a fact, it moves no state
        if fb and fb.get("period_from_ms") is not None:
            r["tests"].append(test("Demo vs Training", None, None, (
                f"same period: Demo {_bps(fb.get('same_demo_mean_bps'))} on {fb.get('same_demo_trades')} trades, Training "
                f"{_bps(fb.get('train_mean_bps'))} on {fb.get('train_trades')}; {fb.get('matched')} matched, gap median "
                f"{_bps(fb.get('matched_gap_median_bps'))}") + (f"; {fb['flag']}" if fb.get("flag") else ""),
                fb.get("matched"), time.strftime("%Y-%m-%d", time.gmtime(fb["period_from_ms"] / 1000)), account=name,
                flag=fb.get("flag")))


def _bps(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:+.1f} bps"


def live_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """Live's own closed trades, each on the row of the strategy it was entered with (B81: from the shared store,
    data/experience/trades.jsonl: its signal row's strategy, else the one strategy of the Live start before it). Before
    the store is built, one row for all of them: a breakout trade must never count as accel."""
    start = _last_start(root / "logs" / "live" / "decisions.jsonl")
    if not start:
        return
    try:
        store = list(read_jsonl(root / "data" / "experience" / "trades.jsonl"))
    except (OSError, ValueError):
        store = []
    done = [t for t in store if isinstance(t, dict) and t.get("source") == "live"]
    if not done:   # no store yet: the closed trades as one group
        done = [{"net": t.get("net"), "strategy": None} for t in _read(root / "logs" / "live" / "closed_trades.json").get("rows")
                or [] if t.get("by_bot") and t.get("fully_closed")]
    when = time.strftime("%Y-%m-%d", time.localtime((start.get("ts_ms") or 0) / 1000))
    for s in sorted({t.get("strategy") or "" for t in done}):
        mine = [t for t in done if (t.get("strategy") or "") == s]
        key, what = (f"rule:{s}:alle trades", f"{s}: every trade") if s else ("live:unknown", "Live trades of an unknown strategy")
        r = _row(rows, key, kind="rule", what=what, strategy=s or None, market="futures, OKX (real money)",
                 timing=EXITS.get(start.get("exit_rule"), f"exit rule {start.get('exit_rule')}"))
        net = sum(float(t.get("net") or 0) for t in mine)
        r["tests"].append(test("Live", None, None, f"${net:+.2f} over {len(mine)} closed trades of the bot "
                               f"({sum(float(t.get('net') or 0) > 0 for t in mine)} won), entered with {s or 'an unknown strategy'}",
                               len(mine), when, exit_rule=start.get("exit_rule")))


def check_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """The checks that run by themselves (tools/checks.py): what each found last, green or red."""
    for c, v in (_read(root / "logs" / "checks" / "checks.json").get("checks") or {}).items():
        if isinstance(v, dict):
            r = _row(rows, f"check:{c}", kind="check", what=f"check {c}: {v.get('name')}", timing=f"runs {v.get('every')}")
            r["tests"].append(test(c, None, bool(v.get("ok")), str(v.get("line")), None, v.get("when")))
            r["fixed"] = "checked"
            if "answered" in v:   # a question (U9): answered once each side has enough trades
                r.update(kind="question", what=f"question {c}: {v.get('name')}",
                         fixed="answered" if v["answered"] else "tested", data=["Live's log, replayed (C17)"])


def cow_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """Cow Milker, the exit added beside today's: its estimate (every round) and its full replay (every other)."""
    got = _read(root / "logs" / "training" / "cow_milker.json")
    if not got:
        return
    r = _row(rows, "exit:cow_milker", kind="rule", what="Cow Milker exit (B126): lock a small win after costs, then give "
             "back at most part of the best gain; entries unchanged", strategy="all", timing="cow_milker")
    e = (got.get("estimate") or {}).get("all") or {}
    if e.get("n"):
        r["tests"].append(test("estimate (mfe)", None, None, f"{_pct(e.get('cow_per_trade_bps'))} per trade against "
                               f"{_pct(e.get('now_per_trade_bps'))} today; an estimate, too rosy", e.get("n"), got.get("made")))
    rp = got.get("replay")
    if isinstance(rp, dict):
        rows_ = rp.get("by_strategy") or {}
        n = sum(v.get("n") or 0 for v in rows_.values())
        cow = sum(v.get("cow_total_bps") or 0 for v in rows_.values())
        now = sum((v.get("now_per_trade_bps") or 0) * (v.get("n") or 0) for v in rows_.values())
        r["tests"].append(test("full replay", "replay", None if n < ENOUGH else cow > now,
                               f"{rp.get('date')}: {_pct(cow / n if n else None)} per trade against {_pct(now / n if n else None)}"
                               " today", n, rp.get("date")))


def adaptation_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """The adaptation test (tools/adaptation.py), one row per part."""
    got = _read(root / "logs" / "training" / "adaptation.json")
    if not got:
        return
    f, s, p = got.get("frozen") or {}, got.get("situations") or {}, got.get("paper") or {}
    ch, months = f.get("chance") or {}, len([m for m in f.get("months") or [] if m.get("gap_bps") is not None])
    gap = ch.get("mean")
    r = _row(rows, "adaptation:frozen", kind="test", what="adaptation 1: the one model learned again every month, "
             "against the same recipe learned once and frozen", strategy="all", timing="the walk-forward's months")
    r["tests"].append(test("learning against frozen", "replay", None if months < 3 or gap is None else gap > 0,
                           str(f.get("said")), None, got.get("made"), p=ch.get("p"),
                           clear=months >= 3 and gap is not None and gap > 0 and not_luck(ch.get("p"))))
    r = _row(rows, "adaptation:situations", kind="test", what="adaptation 2: per market situation, the one model's "
             "choice against always the best single strategy", strategy="all", timing="BTC's 30-day trend, calm or wild")
    r["tests"].append(test("situation choice", "replay", None, str(s.get("said")), None, got.get("made")))
    early = "too early" in str(p.get("said")) or not p.get("weeks")
    totals = p.get("totals") or {}
    r = _row(rows, "adaptation:paper", kind="test", what="adaptation 3: the paper lab's smart account against the best "
             "fixed account, week by week", strategy="all", timing="weeks of paper trading")
    r["tests"].append(test("paper over weeks", "paper", None if early or len(totals) < 2 else
                           totals.get(p.get("smart"), 0) > totals.get(p.get("fixed"), 0), str(p.get("said")), None,
                           got.get("made")))


def loss_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """The loss review's fix (tested in-sample) and its two replay proposals (an idea until a B number tests them)."""
    got = _read(root / "logs" / "training" / "loss_review.json")
    f = got.get("fix")
    if f:
        r = _row(rows, f"fix:{f['filter']}", kind="rule", what=f"loss review fix: {f['filter']}", strategy=f.get("strategy"),
                 timing="the newest replay table, in-sample")
        ok = f.get("passed") if "total_kept_bps" in f else None
        r["tests"].append(test("loss-review filter", "replay", ok, f"{f.get('said')}; keeps {f.get('trades_kept')} of "
                               f"{f.get('trades_all')} trades", f.get("trades_kept"), got.get("made"), p=f.get("p"),
                               clear=bool(ok) and not_luck(f.get("p"))))
    for p in got.get("proposals") or []:
        r = _row(rows, f"proposal:{p['name']}", kind="rule", what=f"proposed (loss review): {p['name']}: {p['idea']}",
                 strategy="all", timing="needs a replay of other exits")
        r["notes"] = ["proposed: replay this change before testing it"]
    for i in got.get("ideas") or []:   # B125 (5, 6): the engine's own sentence, tested next round on unseen trades
        r = _row(rows, f"idea:{i['sentence']}", kind="rule", what=f"loss review idea: {i['sentence']}",
                 strategy=i.get("strategy"), timing="tested next round on trades it has not seen")
        r["notes"] = r["notes"] or ["the engine's idea: in-sample only so far"]
    for t in got.get("tested") or []:
        r = _row(rows, f"idea:{t['filter']}", kind="rule", what=f"loss review idea: {t['filter']}", strategy=t.get("strategy"),
                 timing="trades it had not seen")
        r["tests"].append(test("loss-review idea, unseen trades", "replay", t.get("passed") if "total_kept_bps" in t else None,
                               t.get("said"), t.get("trades_kept"), got.get("made"), p=t.get("p"), clear=bool(t.get("passed"))))


def evolve_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """Every candidate of the strategy search in plain words; its test on trades it had not seen."""
    got = _read(root / "logs" / "training" / "evolve.json")
    for c in got.get("population") or []:
        r = _row(rows, f"evo:{c['id']}", kind="rule", what=f"strategy search candidate {c['id']}: {c['words']}",
                 strategy=c.get("strategy"), timing="the newest replay table, in-sample")
        s = c.get("score") or {}
        if s.get("fitness") is not None:
            r["tests"].append(test("strategy search, both halves", "replay", s["fitness"] > 0,
                                   f"{s['per_trade_bps']:+.1f} bps a trade, halves {s['halves_bps']}", s["n"], got.get("made")))
    for t in got.get("tested") or []:
        u = t["unseen"]
        r = _row(rows, f"evo:{t['id']}", kind="rule", what=f"strategy search candidate {t['id']}: {t['words']}",
                 strategy=t.get("strategy"), timing="trades it had not seen")
        r["tests"].append(test("strategy search, unseen trades", "unseen", u["passed"] if u["p"] is not None else None,
                               f"{u['per_trade_bps']:+.1f} bps a trade", u["n"], got.get("made"), p=u["p"], clear=u["passed"]))


def bench_rows(root: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    """Every bench and return of a challenger (state/bench.json), one plain line each."""
    try:
        from tools import bench
        got = bench.page(root)
    except Exception:  # noqa: BLE001  the ledger shows the rest
        return
    if got["lines"] or got["benched"]:
        r = _row(rows, "check:bench", kind="check", what="the bench rule (B144): a challenger that lost its test 4 rounds "
                 "in a row runs every 4th round until it wins; never deleted", timing="every round")
        r["notes"] = got["lines"][-20:]
        r["data"] = [f"benched now: {', '.join(b['said'] for b in got['benched']) or 'none'}"]
        r["fixed"] = "checked"


def tuning_look(train, trial, pins, comparison, now_ms):
    """Update one ordinary evidence look from started to scored, preserving its trial identity."""
    from tools import evidence

    status = comparison["status"] if comparison else "started"
    matched = comparison["matched"] if comparison else {}
    row = evidence.line(
        "round entry tuning", trial["candidate_id"], matched.get("chance"),
        code_hash=pins["code"], data_window=pins["window"], manifest_id=pins["inputs"],
        cost_column="sim", compared_to=pins["reference"], family=trial["strategy"],
        context=pins["context"],
        arm_trades=[comparison[k]["trades"] for k in ("candidate", "control")] if comparison else None,
    )
    row.update(id=trial["trial_id"], tuning_state=status, parameters=trial["parameters"], exit=trial["exit"],
               cost_model_id=pins["comparison_basis"]["cost_model_id"], execution_cap=pins["comparison_basis"]["cap"],
               input_versions=pins, sample_size=row.get("arm_trades"), net_bps=(
                   comparison["candidate"]["total_bps"] if comparison else None),
               uncertainty_bps=matched.get("vs_control_weekly_range_bps"), rejection_reason=(
                   comparison["reason"] if status in ("insufficient", "rejected") else None),
               market_conditions=comparison["market_conditions"] if comparison else None)
    if comparison:
        row["n_trades"] = comparison["candidate"]["trades"]
    evidence.append(train, [row], now_ms)


def build(root: Path = ROOT) -> Dict[str, Any]:
    """The whole ledger, from the files as they are now."""
    root, rows = Path(root), {}
    train = root / "logs" / "training"
    report = rule_rows(train, rows)
    table = re.match(r"regeltest_(.+?)_\d{8}-\d{4}", report or "")
    rule = table.group(1) if table else "auto_bodem"
    model_rows(root, rule, rows)
    paper_rows(root, rule, rows)
    live_rows(root, rows)
    check_rows(root, rows)
    cow_rows(root, rows)
    adaptation_rows(root, rows)
    loss_rows(root, rows)
    evolve_rows(root, rows)
    bench_rows(root, rows)
    out = []
    for r in rows.values():
        r["what"] = r["what"] or r["id"]
        r["state"] = r.pop("fixed", None) or state(r["tests"])
        out.append(r)
    out.sort(key=lambda r: (ORDER.index(r["state"]), r["kind"] != "model", r["what"]))
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "rule_test": report, "states": {s: sum(r["state"] == s for r in out)
                                                                                    for s in ORDER},
            "rows": out}


def write(root: Path = ROOT) -> Path:
    got = build(root)
    p = Path(root) / "logs" / "training" / "ledger.json"
    atomic_write(p, json.dumps(got, indent=1))
    from tools import desk_db   # the ledger's rows in the database too (a failure is said, never raised)
    desk_db.write(Path(root), "ledger_rows", got["rows"])
    return p


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The learning ledger: every rule, model and account with its tests.")
    ap.add_argument("--root", type=Path, default=ROOT)
    p = write(ap.parse_args(argv).root)
    got = json.loads(p.read_text(encoding="utf-8"))
    print(f"Learning ledger: {len(got['rows'])} rows, " + ", ".join(f"{n} {s}" for s, n in got["states"].items() if n)
          + f". {p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
