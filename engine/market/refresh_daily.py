"""Keeps the analyst's day files fresh (U20), so the replay of new months has them: the US spot ETF flows of BTC
and ETH (Farside's all-data pages, B107) and Coin Metrics' daily on-chain file (BTC and ETH, B110). Public, no key,
no account. B172 adds CoinPaprika's BTC dominance, appended, never rewritten. B246 refreshes the B49 stablecoin supply
and existing Bybit ratio archives, adds new days of Fear & Greed and hours of Coinbase and DVOL,
and records the local Whale Alert and GDELT archive status.

    .venv\\Scripts\\python.exe tools\\refresh_daily.py

The dashboard's hourly look runs it once a day (due, run), as the options snapshot. Each source is fetched whole, but a
day is kept as first seen: a day already in the file keeps its value, so a later correction (Coin Metrics' "flash"
figures, Farside's totals) never reaches Training while Live never had it. A new day is added with its fetch time in
fetched_ms; rows from before B226 have none (legacy). A day not yet complete (today's Coin Metrics row, a Farside day
still unpublished) is not stored until it is. Nothing is removed: a page that changed its layout or answered half leaves
the history as it is. A source that fails keeps its file; the next day tries again. The publish rules stay with the
readers (extra_inputs.etf_values, onchain_values: a day from 12:00 UTC the next day, and not before its fetch time).

the M2 money supply, small monthly files in data/m2, each fetched only when its next release can be out (a month
that has ended plus the source's usual lag; until the new month shows, one small request a day):
  US    Federal Reserve Board H.6 dated Table 1 releases
  euro area  the ECB data API, BSI M2 stock (no key)       Japan  the Bank of Japan's time-series API, M2 (no key)
  FX    the ECB's month-average US$ and yen per euro (no key)
China's M2 has no free source. The euro area and Japan keep a row per revision, each with the time we saw it and the value it replaced.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import append_csv  # noqa: E402
from state import atomic_write  # noqa: E402
import runlock  # noqa: E402
import extra_inputs as xi  # noqa: E402
from engine.market import board_h6  # noqa: E402

FARSIDE = {"btc": "https://farside.co.uk/bitcoin-etf-flow-all-data/",
           "eth": "https://farside.co.uk/ethereum-etf-flow-all-data/"}
CM_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_START, CM_METRICS = "2020-01-01", "FlowInExNtv,FlowOutExNtv,TxCnt,AdrActCnt"
HEADERS = {"User-Agent": "okx-desk-refresh/1.0"}   # a plain client name, nothing about the owner
DAY_S, HOUR_S = 86_400, 3_600
ECB_API = "https://data-api.ecb.europa.eu/service/data/"
ECB_M2 = ECB_API + "BSI/M.U2.Y.V.M20.X.1.U2.2300.Z01.E"   # euro area M2 stock, working-day and seasonally adjusted, EUR million
ECB_FX = ECB_API + "EXR/M.{}.EUR.SP00.A"                    # month average of the reference rate: units of {} per euro
BOJ_API = "https://www.stat-search.boj.or.jp/api/v1/getDataCode"
BOJ_M2 = "MAM1NAM2M2MO"   # M2, average amounts outstanding, original series, 100 million yen (a year-on-year needs no adjustment)
M2_AFTER_DAYS = {"ea": 24, "jp": 8, "fx": 1}   # check from this many days after the month that should come next has ended
PAPRIKA_URL = "https://api.coinpaprika.com/v1/global"   # free, no key; bitcoin_dominance_percentage
BYBIT_ARCHIVE = re.compile(r"[A-Z0-9]+USDT_ratio_1d\.csv\Z")
PROTECTED = re.compile(r"key|secret|token|api|settings", re.I)


def _number(cell: str) -> str:
    """Farside's cell: '1,234.5', '(95.1)' for an outflow, '-' or '' for none."""
    c = cell.strip().replace(",", "")
    if c in ("", "-"):
        return ""
    neg = c.startswith("(") and c.endswith(")")
    try:
        v = float(c.strip("()"))
    except ValueError:
        return ""
    return str(-v if neg else v)


def farside_rows(page: str) -> Tuple[List[str], List[List[str]]]:
    """(header, rows) of a Farside all-data page, in the analyst's file shape: date (ISO), one column per fund, Total."""
    rows = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", page, flags=re.S | re.I):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).replace("\xa0", " ").strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, flags=re.S | re.I)]
        if cells:
            rows.append(cells)
    body = [r for r in rows if re.match(r"\d{2} [A-Z][a-z]{2} 20\d{2}$", r[0])]
    if not body:
        return [], []
    head = next((r for r in rows if len(r) == len(body[0]) and (r[0] == "Date" or re.match(r"^[A-Z]{2,6}$", r[1] or ""))),
                None)
    if head is None or "Total" not in head:
        return [], []
    return (["date"] + [h.replace(" ", "") for h in head[1:]],
            [[dt.datetime.strptime(r[0], "%d %b %Y").date().isoformat()] + [_number(c) for c in r[1:]] for r in body])


def coinmetrics_rows(get: Callable[..., Any], today: str) -> Tuple[List[str], List[List[str]]]:
    """(header, rows) of Coin Metrics' community API for BTC and ETH, every page, in the analyst's file shape."""
    params = {"assets": "btc,eth", "metrics": CM_METRICS, "frequency": "1d", "start_time": CM_START,
              "end_time": today, "page_size": "10000"}
    got_rows, token = [], None
    for _ in range(20):
        got = get(CM_URL, params={**params, **({"next_page_token": token} if token else {})}, headers=HEADERS,
                  timeout=60).json()
        if "error" in got:
            raise RuntimeError(str(got["error"])[:120])
        got_rows += got.get("data", [])
        token = got.get("next_page_token")
        if not token:
            break
    cols = ["asset", "time"]
    for r in got_rows:
        cols += [k for k in r if k not in cols]
    return cols, [[str(r.get(c, "")) for c in cols] for r in got_rows]


def keep(path: Path, header: List[str], rows: List[List[str]], key: List[str], now_ms: int,
         skip: Callable[[Dict[str, str]], bool] = lambda row: False) -> str:
    """First seen, never revised (the CryptoQuant collector's rule). A row whose key is already in the file keeps its
    values and fetch time; a new key is added with now_ms as fetched_ms (the last column). Legacy rows keep an empty
    fetched_ms. A row that skip flags (an unfinished day) is not stored yet. Nothing is removed. Says what happened."""
    if not rows:
        return "kept the old file (0 rows offered)"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        text = ""
    old = [ln.split(",") for ln in text.splitlines() if ln.strip()]
    cols = [c for c in (old[0] if old else header) if c != xi.FETCHED]
    cols += [c for c in header if c not in cols]
    have, body = set(), []
    for line in old[1:]:
        d = dict(zip(old[0], line))
        have.add(tuple(d.get(k, "") for k in key))
        body.append([d.get(c, "") for c in cols] + [d.get(xi.FETCHED, "")])
    legacy = len(body)
    added = 0
    for row in rows:
        d = dict(zip(header, row))
        k = tuple(d.get(c, "") for c in key)
        if k in have or skip(d):
            continue
        have.add(k)
        body.append([d.get(c, "") for c in cols] + [str(now_ms)])
        added += 1
    if not added:
        return f"no new rows ({len(body)} in the file, {legacy} legacy)"
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([*cols, xi.FETCHED])
    w.writerows(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, out.getvalue())
    return f"{added} new rows first seen, {len(body)} in the file ({legacy} legacy, no fetch time)"


def _day_ms(day: str) -> int:
    return int(dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()) * 1000


def _keep_farside(path: Path, page: str, now_ms: int) -> str:
    header, rows = farside_rows(page)
    if not rows:
        return "kept the old file (0 rows offered)"
    at = header.index("Total")
    # a day whose funds have not reported yet is not stored: the next fetch stores it complete
    return keep(path, header, rows, ["date"], now_ms,
                lambda d: xi.etf_unpublished([d.get(c, "") for c in header], at, _day_ms(d["date"])))


def _keep_coinmetrics(path: Path, get: Callable[..., Any], today: str, now_ms: int) -> str:
    header, rows = coinmetrics_rows(get, today)
    # today's row is partial (end_time is today): stored from the next day, and only with its flows and active addresses
    return keep(path, header, rows, ["asset", "time"], now_ms,
                lambda d: d.get("time", "")[:10] >= today or any(d.get(c, "") == "" for c in ("AdrActCnt", "FlowInExNtv", "FlowOutExNtv")))


def _utc_day(ms: int) -> int:
    return ms // (DAY_S * 1000)


def _dominance_days(path: Path) -> List[int]:
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []
    body = lines[1:] if lines and lines[0].startswith("fetched_utc_ms") else lines
    days = []
    for line in body:
        cell = line.split(",", 1)[0].strip()
        if cell.lstrip("-").isdigit():
            days.append(_utc_day(int(cell)))
    return days


def append_btc_dominance(path: Path, root: Path, get: Callable[..., Any], clock: Callable[[], float]) -> str:
    """One CoinPaprika print, appended. fetched_utc_ms is when the response arrived, not when the refresh
    started, and the UTC day of that arrival is the day that may have only one row (a slow answer can cross midnight).
    The check and the append share a file lock, so a CLI run and the dashboard cannot both write that first row.
    A network error is the caller's status line; the file stays as it was."""
    pct = float(get(PAPRIKA_URL, headers=HEADERS, timeout=60).json()["bitcoin_dominance_percentage"])
    arrived = clock()   # the response is in hand; the lock wait is not part of the fetch
    if not math.isfinite(pct) or pct < 0 or pct > 100:
        raise ValueError("bitcoin dominance out of range")
    ms = int(arrived * 1000)
    day = _utc_day(ms)
    lock = runlock.acquire(Path(root) / "state" / "btc_dominance.lock", attempts=20, pause_s=0.05)
    if lock is None:
        raise RuntimeError("btc dominance lock busy")
    try:
        if day in _dominance_days(path):
            return "already have today"
        row = f"{ms},coinpaprika,{format(pct, '.10g')}\n"
        with append_csv(path, newline="\n") as fh:
            if not fh.tell():
                fh.write("fetched_utc_ms,vendor,btc_dominance_pct\n")
            fh.write(row)
        return "1 row appended"
    finally:
        runlock.release(lock)


def _write_rows(path: Path, header: str, rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, header + "\n" + "".join(",".join(str(c) for c in r) + "\n" for r in rows))


def bybit_archives(data: Path) -> List[Path]:
    return sorted(path for path in (data / "bybit").glob("*_ratio_1d.csv")
                  if BYBIT_ARCHIVE.fullmatch(path.name) and not PROTECTED.search(path.name)
                  and not path.is_symlink() and path.is_file())


def _b49_archive(path: Path, column: str) -> Dict[int, Tuple[str, str]]:
    if path.is_symlink():
        raise ValueError("linked daily archive")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if header == ["day_ms", column]:
                return {int(day): (value, "") for day, value in reader}
            if header != ["day_ms", column, xi.FETCHED]:
                raise ValueError("unexpected daily archive header")
            return {int(day): (value, fetched) for day, value, fetched in reader}
    except FileNotFoundError:
        return {}


def keep_b49(path: Path, column: str, rows: dict, start: int, today: int, upper: float, fetched: int) -> str:
    """Keep the original values and timestamps. Stamp newly observed closed UTC days."""
    lock = runlock.acquire(path.with_suffix(".lock"), attempts=20, pause_s=0.05)
    if lock is None:
        raise OSError("daily archive is being written")
    try:
        old = _b49_archive(path, column)
        new = {day: (value, fetched) for day, value in rows.items()
               if day not in old and start <= day < today and day % xi.DAY == 0 and math.isfinite(value) and 0 <= value <= upper}
        if new:
            _write_rows(path, f"day_ms,{column},{xi.FETCHED}", [(day, *row) for day, row in sorted((old | new).items())])
    finally:
        runlock.release(lock)
    newest = max(max(old, default=-1), max(new, default=-1))
    if newest < 0:
        return "no usable closed day offered"
    return f"{len(new)} closed days added, newest {_utc_date(newest)}"


def _utc_date(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def _stablecoin(path: Path, cid: int, get: Callable[..., Any], today: int, clock: Callable[[], float]) -> str:
    import download_binance as download

    column = "supply_usd"
    rows = get(download.LLAMA_URL.format(cid), headers=HEADERS, timeout=10).json()
    return keep_b49(path, column, download.stablecoin_rows(rows), 0, today, math.inf, int(clock() * 1000))


def _bybit(path: Path, get: Callable[..., Any], today: int, clock: Callable[[], float]) -> str:
    import download_binance as download

    column = "buy_ratio"
    old = _b49_archive(path, column)
    last = max((day for day in old if day < today), default=0)
    start = max(today - download.BYBIT_DAYS * xi.DAY, min(last + xi.DAY, today - 7 * xi.DAY))
    if all(day in old for day in range(start, today, xi.DAY)):
        return f"already current, newest {_utc_date(last)}"
    symbol = path.name.removesuffix("_ratio_1d.csv")
    got = get(download.BYBIT_URL.format(symbol, start, today - 1), headers=HEADERS, timeout=4).json()
    if got.get("retCode") != 0:
        raise RuntimeError("Bybit declined the ratio request")
    return keep_b49(path, column, download.bybit_rows(got), start, today, 1, int(clock() * 1000))


def _fear_greed(path: Path, get: Callable[..., Any]) -> str:
    """Adds the published days the file does not have; a day already there keeps its value."""
    import download_binance as download

    rows = get(download.FNG_URL, headers=HEADERS, timeout=30).json()["data"]
    old = dict(line.split(",") for line in path.read_text(encoding="utf-8").splitlines()[1:] if line)
    new = {_utc_date(int(r["timestamp"]) * 1000): str(int(r["value"])) for r in rows if 0 <= int(r["value"]) <= 100} | old
    atomic_write(path, "observation_date,FEARGREED\n" + "".join(f"{day},{v}\n" for day, v in sorted(new.items())))
    return f"{len(new) - len(old)} days added, newest {max(new)}"


def _hours(path: Path, fetch: Callable[..., Any], get: Callable[..., Any], clock: Callable[[], float]) -> str:
    """Adds the ended hours since a day before the file's last one (that one may have been saved while it ran). An hour the
    exchange did not publish stays out; a half answer changes nothing."""
    import download_binance as download

    now = int(clock() * 1000)
    rows, whole = fetch(lambda url: io.StringIO(get(url, headers=HEADERS, timeout=30).text), max(xi.hourly(path)[0]) - xi.DAY, now)
    if not whole:
        raise OSError("half an answer")
    return download.save_hourly(path, {t: v for t, v in rows.items() if t + 3_900_000 <= now}, True)[1]


def _whale_status(data: Path) -> str:
    import news

    path = data / "Whale_alert" / "whale_hourly_flows.csv"
    try:
        _, last = news.archive_ends(path, True)
        stamp = last.split(",", 1)[0]
        dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    except (OSError, ValueError):
        return "waiting for a readable owner-provided Whale Alert export"
    return f"manual export; newest saved hour {stamp} UTC"


def _news_status(data: Path) -> str:
    import news

    coverage = news.progress(data)
    if (data / "news" / "gdelt_hourly_crypto_econ.csv").is_file() and coverage:
        return f"finished archive; {coverage}"
    return f"paused U20 backfill; {coverage or 'no usable checkpoint'}"


def _next_due(path: Path, now: float, days: int) -> bool:
    """Whether the month after the newest one in this file can be out: it has ended and `days` have passed."""
    months = [xi.month_index(r[0]) for r in xi._csv_rows(path) if r and len(r[0]) >= 7 and r[0][:4].isdigit()]
    return not months or now * 1000 >= xi.month_end(max(months) + 1) + days * DAY_S * 1000


def _ecb_rows(text: str) -> List[Tuple[str, str]]:
    """(month, value) of an ECB csvdata answer."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "TIME_PERIOD" not in reader.fieldnames or "OBS_VALUE" not in reader.fieldnames:
        raise RuntimeError("not an ECB data file")
    return [(r["TIME_PERIOD"], r["OBS_VALUE"]) for r in reader if r["OBS_VALUE"] not in ("", None)]


def _boj_rows(text: str) -> List[Tuple[str, str]]:
    """(month, value) of the Bank of Japan's csv answer for one series; a status other than 200 is an error."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "STATUS,200":
        raise RuntimeError("the BoJ did not answer 200")
    head = next((i for i, ln in enumerate(lines) if ln.startswith("SERIES_CODE,")), None)
    if head is None:
        raise RuntimeError("no series in the BoJ's answer")
    cols = lines[head].split(",")
    at, vi = cols.index("SURVEY_DATES"), cols.index("VALUES")
    out = []
    for ln in lines[head + 1:]:
        p = ln.split(",")
        if len(p) > max(at, vi) and p[0] == BOJ_M2 and len(p[at]) == 6 and p[vi] not in ("", "null"):
            out.append((f"{p[at][:4]}-{p[at][4:]}", p[vi]))
    return out


def _append_revisions(path: Path, header: str, rows: List[Tuple[str, str]], now: float) -> str:
    """The euro area's and Japan's months have no vintages, so a row is added for each month we have not seen and
    for each value that changed, with the time we saw it. The rows of the first download carry that download's time: the
    reader knows nothing of them before it, because the source had revised them by then. A changed value is a new row
    with the value it replaced in the last column, so the size of each revision can be read from the file later.
    Nothing is ever overwritten."""
    if not rows:
        raise RuntimeError("no rows offered")
    old = [[*r[:4], *([""] * (4 - len(r[:4])))] for r in xi._csv_rows(path)]
    last = {r[0]: r[1] for r in old}
    seen = str(int(now * 1000))
    add = [[m, v, seen, last.get(m, "")] for m, v in rows if m not in last or abs(float(v) - float(last[m])) > 1e-9]
    if add:
        _write_rows(path, header, [*old, *add])
    return f"{len(add)} rows added ({'first download' if not old else 'new or revised'}), {len(old) + len(add)} in the file"


def m2_ea(path: Path, get: Callable[..., Any], now: float, clock: Callable[[], float] = time.time) -> str:
    """The euro area's M2 stock (ECB BSI, EUR million, working-day and seasonally adjusted). now: when the refresh
    started (it only decides whether a release can be out); the rows are stamped with the moment the answer arrived (clock)."""
    if not _next_due(path, now, M2_AFTER_DAYS["ea"]):
        return "no new release due"
    text = get(ECB_M2, params={"format": "csvdata", "startPeriod": "2018-01", "detail": "dataonly"},
               headers=HEADERS, timeout=60).text
    return _append_revisions(path, "observation_month,m2_meur,seen_ms,previous_meur", _ecb_rows(text), clock())


def m2_jp(path: Path, get: Callable[..., Any], now: float, clock: Callable[[], float] = time.time) -> str:
    """Japan's M2 (Bank of Japan, average amounts outstanding, 100 million yen); stamped as m2_ea."""
    if not _next_due(path, now, M2_AFTER_DAYS["jp"]):
        return "no new release due"
    text = get(BOJ_API, params={"format": "csv", "lang": "en", "db": "MD02", "code": BOJ_M2, "startDate": "201801"},
               headers=HEADERS, timeout=60).text
    return _append_revisions(path, "observation_month,m2_100m_yen,seen_ms,previous_100m_yen", _boj_rows(text), clock())


def m2_fx(path: Path, get: Callable[..., Any], now: float) -> str:
    """The ECB's month-average US$ and yen per euro for every month that has ended (the running month is left out)."""
    if not _next_due(path, now, M2_AFTER_DAYS["fx"]):
        return "no new release due"
    rate = {}
    for cur in ("USD", "JPY"):
        text = get(ECB_FX.format(cur), params={"format": "csvdata", "startPeriod": "2018-01", "detail": "dataonly"},
                   headers=HEADERS, timeout=60).text
        rate[cur] = dict(_ecb_rows(text))
    rows = [[m, rate["USD"][m], rate["JPY"][m]] for m in sorted(rate["USD"])
            if m in rate["JPY"] and xi.month_end(xi.month_index(m)) <= now * 1000]
    if not rows:
        raise RuntimeError("no rates offered")
    old = len(xi._csv_rows(path))
    if len(rows) < old:
        return f"kept the old file ({len(rows)} rows offered, {old} there)"
    _write_rows(path, "observation_month,usd_per_eur,jpy_per_eur", rows)
    return f"{len(rows)} rows ({len(rows) - old} new)"


def status_file(root: Path) -> Path:
    return Path(root) / "state" / "refresh_daily.json"


def due(root: Path, now: float) -> bool:
    try:
        last = float(json.loads(status_file(root).read_text(encoding="utf-8")).get("ran_s") or 0)
    except (OSError, ValueError):
        last = 0.0
    return now - last >= DAY_S - HOUR_S


def run(root: Path, now: float, get: Callable[..., Any] | None = None,
        clock: Callable[[], float] | None = None) -> Dict[str, str]:
    """Each source once; a failure keeps that file. Notes when it ran (also after a failure: tomorrow again).
    clock: when an answer is stamped (the moment it arrived), including stablecoins and Bybit.
    The refresh's own `now` is not that moment."""
    if get is None:
        from engine.market import source_links
        get = source_links.get
    if clock is None:
        clock = time.time
    import download_binance as download

    data, said = Path(root) / "data", {}
    # Bind both k and u so each job fetches its own URL.
    now_ms = int(now * 1000)
    jobs = {f"farside {k}": (lambda k=k, u=u: _keep_farside(data / "etf" / f"farside_{k}_flows.csv",
                                                            get(u, headers=HEADERS, timeout=60).text, now_ms))
            for k, u in FARSIDE.items()}
    jobs["coinmetrics"] = lambda: _keep_coinmetrics(data / "onchain" / "coinmetrics_btc_eth_daily.csv", get,
                                                    time.strftime("%Y-%m-%d", time.gmtime(now)), now_ms)
    m2 = data / "m2"
    jobs["m2 us"] = lambda: board_h6.refresh(data, as_of=dt.datetime.fromtimestamp(now, dt.timezone.utc).date())
    jobs["m2 euro area"] = lambda: m2_ea(m2 / xi.M2_FILES["ea"], get, now, clock)
    jobs["m2 japan"] = lambda: m2_jp(m2 / xi.M2_FILES["jp"], get, now, clock)
    jobs["m2 fx"] = lambda: m2_fx(m2 / xi.M2_FILES["fx"], get, now)
    jobs["btc dominance"] = lambda: append_btc_dominance(data / "macro" / "BTC_DOMINANCE.csv", root, get, clock)
    today = now_ms // xi.DAY * xi.DAY
    for coin, cid in download.STABLES.items():
        jobs[f"stablecoin {coin}"] = lambda coin=coin, cid=cid: _stablecoin(
            data / "macro" / f"STABLE_{coin}.csv", cid, get, today, clock)
    bybit = bybit_archives(data)
    if not bybit:
        said["bybit ratio"] = "waiting for a Bybit ratio archive"
    for path in bybit:
        jobs[f"bybit {path.name.removesuffix('_ratio_1d.csv')}"] = lambda path=path: _bybit(path, get, today, clock)
    macro = data / "macro"
    for name, path, job in (("fear & greed", macro / "FEARGREED.csv", _fear_greed),
                            ("coinbase", macro / "COINBASE_BTCUSD.csv", lambda p, g: _hours(p, download.coinbase, g, clock)),
                            ("dvol", macro / "DVOL_BTC.csv", lambda p, g: _hours(p, download.dvol, g, clock))):
        if path.is_file():   # download_binance makes the file, with the years before
            jobs[name] = lambda path=path, job=job: job(path, get)
    jobs["whale alert"] = lambda: _whale_status(data)
    jobs["gdelt news"] = lambda: _news_status(data)
    for name, job in jobs.items():
        try:
            said[name] = job()
        except Exception as e:  # noqa: BLE001  that source only
            said[name] = f"failed ({type(e).__name__})"
    status_file(root).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(status_file(root), json.dumps({"ran_s": now, "said": said}))
    return said


def _yesterday(now: float) -> dt.date:
    return dt.datetime.fromtimestamp(now, dt.timezone.utc).date() - dt.timedelta(days=1)


def open_interest_due(root: Path, now: float) -> bool:
    """Yesterday's (UTC) open interest files are not in yet."""
    try:
        return json.loads((Path(root) / "state" / "open_interest.json").read_text(encoding="utf-8"))["day"] != str(_yesterday(now))
    except (OSError, ValueError, KeyError, TypeError):
        return True


def open_interest(root: Path, now: float, run=subprocess.run) -> bool:
    """Binance's daily open interest files of last month and this one, for the coins of the newest round. No round fetches
    them, and Training, Demo and Live read them. The download calls a file that is not published yet no fault, so BTCUSDT is
    the witness: without its file of yesterday the day is not in, and the next hourly look asks for what is missing."""
    from tools import outcomes

    scope = outcomes.load_scope(root)
    if scope is None:
        return False
    day, folder = _yesterday(now), xi._folder(Path(root) / "data", "metrics")
    month = (day + dt.timedelta(days=1)).replace(day=1)
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS} if os.name == "nt" else {}
    whole = run([sys.executable, "-u", str(Path(root) / "tools" / "download_binance.py"), "--symbols", ",".join(dict.fromkeys(("BTCUSDT", *scope["ranked"]))),
                 "--interval", "", "--start", f"{month - dt.timedelta(days=1):%Y-%m}", "--end", f"{month:%Y-%m}",
                 "--metrics", "--metrics-out", str(folder), "--workers", "3",
                 "--max-minutes", "10"], cwd=str(root), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **flags).returncode == 0
    whole = whole and (folder / "BTCUSDT" / f"BTCUSDT-metrics-{day}.zip").is_file()
    if whole:
        atomic_write(Path(root) / "state" / "open_interest.json", json.dumps({"day": str(day), "ran_s": now}))
    return whole


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B117: refresh the ETF flow and Coin Metrics day files (public).")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    for name, line in run(a.root, time.time()).items():
        print(f"  {name}: {line}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
