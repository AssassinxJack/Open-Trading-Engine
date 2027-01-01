"""What Demo keeps of a model that goes on learning. Not one rule stands here: which line may trade, the alarms, the evidence and
which trade is one bet too many are asked of the exam's own code (engine_policy.decide, engine_adaptive.Watch, portfolio.Risk). This file writes down and reads back.

In logs/paper_lab/adaptive/<account>/:
  month-<border>.json      a sealed policy: the lists, the model and the threshold made at that border; month-<border>.parquet: the past signals of its lines
  start.json               what the exam's followed signals said when it ended
  signals-YYYY-MM.jsonl    every hour that was decided, with every signal in it, written before anything is opened; only added to, as far as state.json says
  results-*.parquet        what became of the followed signals, named by state.json
  state.json               everything the evidence stands on, how far it was worked out, and the length and digest of the signals. It is written last: what it does not name did
                           not happen, and what it names has to be there. It also keeps the last decided hour, which Demo's own journal must know too.

prepare(), daily_look() and decide() are all that Demo does with a book. They run on a thread of their own, never on the one that watches prices and stops."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from contextlib import closing
from uuid import uuid4

import numpy as np

from engine.core.state import atomic_output, atomic_write
from engine.demo.compass_journal import DB_NAME
from engine.decisions import approved, engine_policy, evidence, portfolio
from engine.learning import engine_adaptive, engine_model
from engine.learning.manifest import digest, sha256

HOME = Path("logs/paper_lab/adaptive")
DAY_MS, HOUR_MS = evidence.DAY_MS, evidence.HOUR_MS
BACK_DAYS = evidence.LATE_DAYS + 2   # a day that is not whole by then is given up
ROWS = ("line", "symbol", "side", "decision_ms", "known_ms", "received_ms", "net_bps", "expected_cost_bps", "said", "why")
NOT_YET = "The results of the followed signals are not in yet, so it opens nothing new."
TORN = "Its saved record is damaged, so it opens no new trades."


def day_of(ms):
    return int(ms // DAY_MS)


def last_look(ms):
    """The newest daily look that a decision at this moment may know of: one before it."""
    return int((ms - 1 - evidence.FOLLOWED_AT) // DAY_MS * DAY_MS + evidence.FOLLOWED_AT)


def first_look_day(look):
    return (day_of(look) - BACK_DAYS) * DAY_MS


class Book:
    def __init__(self, folder, policy):
        """policy: the one of the published account; the months that follow lie in the folder. Raises when something saved is not what it was."""
        self.folder, self.version, self.round_id = Path(folder), policy["model_version"], policy["round_id"]
        self.checked_files = {}
        self.start = start = self._read("start.json")
        if start is None or start["model_version"] != self.version:
            raise ValueError("the start is missing or of another model")
        saved = self._read("state.json")
        if saved is None:
            if any(self.folder.glob("results-*.parquet")) or any(self.folder.glob("signals-*.jsonl")):
                raise ValueError("the saved state is missing")
            saved = {"model_version": self.version, "kept": start["kept"], "looked_ms": None, "months": [], "lines": start["lines"], "since_ms": None, "decided": [self._journal()] * 2}
        if saved["model_version"] != self.version:
            raise ValueError("the state is of another model")
        self.state = saved
        self.months, self.lines = {}, list(saved["lines"])      # a line keeps its place for good: an open position names it by its place
        for border, from_ms, version in saved["months"]:
            self.months[border] = {**self._month(border), "from_ms": from_ms}
            if self.months[border]["policy"]["model_version"] != version:
                raise ValueError(f"month {border} is another one than it was")
        self.rows = self._table(*saved["results"]) if "results" in saved else empty()
        self.log = {}
        self._logs()
        self._watch()

    # ---------- the files ----------
    def _read(self, name):
        path = self.folder / name
        if not path.is_file():
            return None
        body = json.loads(path.read_bytes())
        if body.pop("digest") != digest(body):
            raise ValueError(f"{name} is not what was written")
        return body

    def _write(self, name, body):
        body = json.loads(json.dumps(body, allow_nan=False))
        atomic_write(self.folder / name, json.dumps({**body, "digest": digest(body)}, allow_nan=False))

    def _month(self, border):
        body = self._read(f"month-{border}.json")
        if body is None or body["border_ms"] != border or body["policy"]["round_id"] != self.round_id:
            raise ValueError(f"month {border} is missing or of another round")
        table = f"month-{border}.parquet", body["parquet_sha256"]
        self._checked(*table)
        policy = body["policy"]
        return {"border_ms": border, "policy": policy, "runtime": engine_policy.load(policy), "table": table}

    def _checked(self, name, wanted):
        path = self.folder / name
        if path.parent != self.folder or path.resolve() != self.folder.resolve() / name or not name.startswith(("results-", "month-")):
            raise ValueError(f"{name} is not what was written")
        stat = path.stat()
        identity = stat.st_size, stat.st_mtime_ns, stat.st_ino, wanted
        if self.checked_files.get(name) != identity:
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != wanted:
                    raise ValueError(f"{name} is not what was written")
            self.checked_files[name] = identity
        return path

    def _table(self, name, wanted):
        import pyarrow.parquet as pq

        table = pq.read_table(self._checked(name, wanted), partitioning=None)
        return {k: table[k if k in table.column_names else "known_ms"].to_numpy(zero_copy_only=False) for k in ROWS}      # the past that a round lays down came in long ago

    def _save(self):
        self.state["lines"] = self.lines
        self.state["months"] = [[border, month["from_ms"], month["policy"]["model_version"]] for border, month in self.months.items()]
        self._write("state.json", self.state)
        if "results" in self.state:
            for path in self.folder.glob("results-*.parquet"):
                if path.name != self.state["results"][0]:
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    self.checked_files.pop(path.name, None)

    def checked(self):
        """The one rule before anything is written: the state on disk is the one in memory, the signals are what it names, and the last hour in Demo's journal is the last one it
        decided, or the one that was there then (Demo stopped before it wrote its journal). Else it raises, and nothing is cut off or written over."""
        saved = self._read("state.json")
        if self._read("start.json") != self.start or saved is None and self.state["since_ms"] is not None or saved is not None and digest(saved) != digest(self.state):
            raise ValueError("the saved book changed")
        if "results" in self.state:
            self._checked(*self.state["results"])
        self._logs()
        last = self._journal()
        if last not in self.state["decided"]:
            raise ValueError(f"the saved book knows the hours {self.state['decided']}, Demo's journal has {last}")

    def _journal(self):
        """The last hour that Demo's own journal has of this account, or None. Raises when it can not be read."""
        path = self.folder.parent.parent / DB_NAME
        if not path.exists():
            return None
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'decisions'").fetchone():
                return None
            return db.execute("SELECT max(bar) FROM decisions WHERE account = ?", (self.folder.name,)).fetchone()[0]

    def _logs(self):
        """{file: its signals as far as the state says}. Raises when that is not there any more: a lost hour would look like one that Demo slept."""
        out = {}
        for name, (length, wanted) in sorted(self.state.setdefault("log", {}).items())[-2:]:
            with open(self.folder / name, "rb") as source:
                out[name] = source.read(length)
            self.log[name] = hashlib.sha256(out[name])
            if len(out[name]) != length or self.log[name].hexdigest() != wanted:
                raise ValueError(f"{name} is not what was written")
        return out

    # ---------- the months ----------
    def arrive(self, now_ms):
        """A new month's file counts from the first whole day after it was seen here; the first of all at once. None before it is ready, three days after its border."""
        there = sorted(int(path.stem[6:]) for path in self.folder.glob("month-*.json"))
        for border in there:
            if border in self.months or self.months and border < max(self.months):
                continue
            month = self._month(border)
            first = (day_of(now_ms) + 1) * DAY_MS if self.months else int(now_ms // HOUR_MS * HOUR_MS)
            self.months[border] = {**month, "from_ms": max(first, border + engine_adaptive.READY_MS)}
            if self.state["since_ms"] is None:
                self.state.update(since_ms=self.months[border]["from_ms"], looked_ms=last_look(now_ms))
            self._save()

    def month(self, now_ms):
        """The month whose lists and model decide at this moment; its lines come on when it begins."""
        month = max((m for m in self.months.values() if m["from_ms"] <= now_ms), key=lambda m: (m["from_ms"], m["border_ms"]), default=None)
        if month:
            body = self._read(f"month-{month['border_ms']}.json")
            if body is None or body["policy"] != month["policy"] or body["parquet_sha256"] != month["table"][1]:
                raise ValueError("the month's policy changed")
            self._checked(*month["table"])
        if month and self.state.get("on") != month["border_ms"]:
            lines = month["policy"]["approved"]["lines"]
            known = {evidence.key_of(line) for line in self.lines}
            fresh = known | {evidence.key_of(line) for line in lines} if not self.state.get("on") else {evidence.key_of(line) for line in lines} - known
            past = self._table(*month["table"])
            new = np.isin(past["line"], list(fresh))
            self.rows = {name: np.concatenate([self.rows[name], past[name][new]]) for name in ROWS}      # of a line that was followed here, its own record goes on
            self.lines += [line for line in lines if evidence.key_of(line) not in known]
            self._save_rows()
            self._watch()
            self.watch.advance(now_ms)
            self.watch.put_on(lines, month["from_ms"], month["border_ms"])
            self.state.update(on=month["border_ms"], kept=self.watch.kept(now_ms))
            self._save()
        return month

    # ---------- each hour ----------
    def fault(self, now_ms):
        """Why it may open nothing at this hour, or None."""
        return NOT_YET if self.state["looked_ms"] is None or self.state["looked_ms"] < last_look(now_ms) else None

    def write(self, now_ms, month, signals):
        """An hour that was decided, with every signal of the lists: [(line key, symbol, side, score or None, expected costs, why it may not trade or None)]. It is there, and
        the state says so, before anything is opened on it."""
        self.checked()
        name = f"signals-{datetime.fromtimestamp(now_ms / 1000, timezone.utc):%Y-%m}.jsonl"
        length, _ = self.state["log"].get(name, (0, None))
        text = (json.dumps({"hour_ms": now_ms, "month": month["border_ms"], "signals": signals}, allow_nan=False) + "\n").encode()
        with open(self.folder / name, "r+b" if (self.folder / name).is_file() else "x+b") as out:
            if out.seek(0, os.SEEK_END) < length:
                raise ValueError(f"{name} is not what was written")
            out.truncate(length)      # what the state does not name did not happen
            out.seek(length)
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        mark = self.log.setdefault(name, hashlib.sha256())
        mark.update(text)
        self.state["log"][name] = [length + len(text), mark.hexdigest()]
        self.state["decided"] = [self._journal(), now_ms]
        self._save()

    def written(self, first_ms):
        """{(line key, symbol, side, hour): (score, costs, why)} of the hours from first_ms on."""
        out = {}
        for text in b"".join(self._logs().values()).splitlines():
            row = json.loads(text)
            if row["hour_ms"] >= first_ms:
                out.update({(key, symbol, side, row["hour_ms"]): (said, costs, why) for key, symbol, side, said, costs, why in row["signals"]})
        return out

    def admit(self, now_ms, cash, book, candidates, closes):
        """portfolio.Risk's word on the signals of this hour. closes: (t0, {symbol: row}, [coin, hour])."""
        return portfolio.Risk(*closes, self.watch.shadows()).admit(now_ms, cash, book, candidates)

    # ---------- once a day ----------
    def look(self, now_ms, results):
        """The daily look at 04:00 UTC: what became of the signals, and what that says. results(lines, first_ms, until_ms): trades(every=True) of Demo's own
        numbers. The same look twice, or one after days without any, ends in the same state."""
        look = last_look(now_ms)
        first = first_look_day(look)
        if not self.months or self.state["looked_ms"] is not None and self.state["looked_ms"] >= look:
            return
        self.checked()
        until, said, waits = day_of(look) * DAY_MS, self.written(first), set()
        keys = [evidence.key_of(line) for line in self.lines]
        for lo, hi, lines in self.spans(first, until):
            new = self._due(results(lines, lo // DAY_MS * DAY_MS, hi), lines, said, lo, hi, look, waits)
            at = np.arange(len(new["line"])) + len(self.rows["line"])
            self.rows = {name: np.concatenate([self.rows[name], new[name]]) for name in ROWS}
            self._watch(self.watch)
            self.watch.follow({"at": at, "line": np.array([keys.index(key) for key in new["line"]], int), "said": new["said"].astype(float)}, self.lines)
        self.watch.advance(look + 1)
        floor = (look - portfolio.LOOK_BACK_MS) // DAY_MS * DAY_MS
        self.rows = {name: col[self.rows["decision_ms"] >= floor] for name, col in self.rows.items()}
        self._save_rows()
        self.state.update(looked_ms=look, kept=self.watch.kept(look + 1))
        if self.watch.missed:
            self.state["last_missed"] = self.watch.missed[-1]
        self._save()

    def spans(self, first_ms, until_ms):
        """Each month with its own lists, inside these moments: [(from, to, lines)]."""
        starts = sorted((month["from_ms"], border) for border, month in self.months.items())
        out = [(max(first_ms, start), int(min(until_ms, end)), self.months[border]["policy"]["approved"]["lines"]) for (start, border), end in zip(starts, [*(at for at, _ in starts[1:]), math.inf])]
        return [(lo, hi, lines) for lo, hi, lines in out if lo < hi and lines]

    def waiting(self, signals):
        """{coin: the first day of a signal that still waits for its result}. signals: [(line key, coin, moment)]."""
        since = {}
        for key, symbol, ms in signals:
            if day_of(ms) not in self.watch.seen.get(key, {}):
                since[symbol] = min(since.get(symbol, ms), day_of(ms) * DAY_MS)
        return since

    def _due(self, table, lines, said, lo, hi, look, waits):
        """The signals of the days that come in at this look: of every strategy in a market its days in their order, up to the first that still waits; then the later ones wait too, also those of the next month."""
        keys = [evidence.key_of(line) for line in lines]
        rows = {}
        if table is not None:
            names = ("line", "symbol", "side", "decision_ms", "exit_ms", "known_ms", "received_ms", "net_bps", "expected_cost_bps", "market", "busy30")
            got = [table[name if name in table.column_names else "known_ms"].to_pylist() for name in names]
            listing = {"lines": lines}
            for place, symbol, side, ms, left, known, received, net, costs, market, busy in zip(*got):
                if lo <= ms < hi and approved.line_of(listing, lines[place], market, busy)[0] == place:
                    there = math.isfinite(net)
                    rows[keys[place], symbol, int(side), int(ms)] = [float(max(left, known)) if there else math.inf, float(received) if there else math.inf, float(net) if there else math.nan, float(costs)]
        for name, (_, costs, _) in said.items():   # written down here, and the numbers of now do not have it: it has no result
            if name[0] in keys and lo <= name[3] < hi:
                rows.setdefault(name, [math.inf, math.inf, math.nan, math.nan if costs is None else costs])
        days = {}
        for name in rows:
            days.setdefault(evidence.pair_of(lines[keys.index(name[0])]), {}).setdefault(day_of(name[3]), []).append(name)
        out = []
        for pair, some in days.items():
            for day in sorted(some) if pair not in waits else ():
                if day in self.watch.seen.get(some[day][0][0], {}):
                    continue
                ready = max((day + 1) * DAY_MS, *(rows[name][0] for name in some[day]))
                if engine_model.followed(ready) > look and engine_adaptive.give_up(day) > look:
                    waits.add(pair)
                    break
                for name in some[day]:      # one that comes in at a later look than it could have belongs to this one, never to an earlier
                    rows[name][0] = max(rows[name][0], look - DAY_MS)
                out += [(*name, *rows[name], *(said.get(name, (None, None, None))[i] for i in (0, 2))) for name in some[day]]
        cols = list(zip(*sorted(out, key=lambda one: one[3]))) if out else [()] * len(ROWS)
        line, symbol, side, ms, known, received, net, costs, words, why = cols
        return {"line": np.array(line, object), "symbol": np.array(symbol, object), "side": np.array(side, np.int8), "decision_ms": np.array(ms, np.int64), "known_ms": np.array(known, float),
                "received_ms": np.array(received, float), "net_bps": np.array(net, np.float32), "expected_cost_bps": np.array(costs, np.float32), "said": np.array([math.nan if x is None else x for x in words], float),
                "why": np.array(["" if x is None else x for x in why], object)}

    # ---------- between the two ----------
    def _save_rows(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.folder / f"results-{uuid4().hex}.parquet"
        with atomic_output(path) as draft:
            pq.write_table(pa.table({name: pa.array(self.rows[name].tolist(), pa.string()) if self.rows[name].dtype == object else self.rows[name] for name in ROWS}), draft, compression="zstd")
        self.state["results"] = [path.name, sha256(path)]

    def _watch(self, now=None):
        """The exam's own Watch over what is saved here. now: the one that goes on with more rows."""
        keys, coins = {evidence.key_of(line): i for i, line in enumerate(self.lines)}, sorted(set(self.rows["symbol"]))
        rows, number = self.rows, {name: i for i, name in enumerate(coins)}
        got = {"asked": self.lines, "coins": np.array(coins, object), "source": np.array([keys[k] for k in rows["line"]], np.int32), "coin": np.array([number[s] for s in rows["symbol"]], np.int32),
               "logged": np.zeros(len(rows["line"]), bool), **{name: rows[name] for name in ("side", "decision_ms", "known_ms", "net_bps")}}
        self.watch = engine_adaptive.Watch(got, kept=now.kept(0) if now else self.state["kept"])


def empty():
    kinds = {"line": object, "symbol": object, "side": np.int8, "decision_ms": np.int64, "known_ms": float, "received_ms": float, "net_bps": np.float32, "expected_cost_bps": np.float32, "said": float, "why": object}
    return {name: np.empty(0, kind) for name, kind in kinds.items()}


# ---------- what Demo asks, on the book's own thread ----------
def prepare(book, folder, policy, hour_ms):
    """The book as it decides at this hour, and what the thread of the stops may know of it: (book, view)."""
    book = book or Book(folder, policy)
    book.checked()
    book.arrive(hour_ms)
    month = book.month(hour_ms)
    return book, {"hour": hour_ms, "lines": month["policy"]["approved"]["lines"] if month else [], "border_ms": month and month["border_ms"],
                  "from_ms": min((one["from_ms"] for one in book.months.values()), default=None), "looked_ms": book.state["looked_ms"], "missed": list(book.watch.missed)}


def daily_look(book, now_ms, symbols, cal, snapshot, until_ms):
    """The daily look: Rust replays every signal of the days that wait, also of the hours that Demo missed, on Demo's own hours; then only the coins that fired are asked for their
    minutes, inside the one budget of every reader and not after until_ms. snapshot: (hour, bars, features) of an hour that was read already."""
    from engine.backtest import engine
    from engine.market import feature_live, features

    at = last_look(now_ms)
    first, until = first_look_day(at), at // DAY_MS * DAY_MS
    spans, written = book.spans(first, until), book.written(first)
    names = {"BTCUSDT", "ETHUSDT", *symbols, *(symbol for _, symbol, _, _ in written)}
    needed = max([9_600, *(engine.hours_needed(lines) + (at - lo // DAY_MS * DAY_MS) // HOUR_MS for lo, _, lines in spans)])      # the first day that is replayed looks back as far as the last
    if not spans:
        bars, hours = {}, {}
    elif snapshot and snapshot[0] == at and snapshot[1]["hours"] >= needed and names <= set(snapshot[1]["symbols"]):
        _, bars, hours = snapshot
    else:
        bars, hours = features.bars(sorted(names), at, needed)
    fired = [(key, symbol, ms) for key, symbol, _, ms in written]
    for lo, hi, lines in spans:
        got = engine.followed(lines, bars, hours, feature_live.Followed(funding={}), lo, hi, cal=cal).to_pydict()
        fired += [(evidence.key_of(lines[place]), symbol, ms) for place, symbol, ms in zip(got["line"], got["symbol"], got["decision_ms"])]
    since = {symbol: ms - DAY_MS for symbol, ms in book.waiting(fired).items()}      # its costs look back a day
    minutes = feature_live.followed_minutes(since, at, ask=feature_live.Binance(pace=6.0, until=until_ms))      # 600 of weight a minute is 60 coins

    def results(active, lo, hi):
        """trades(), and beside each result when the last answer behind it came in."""
        table = engine.followed(active, bars, hours, minutes, lo, hi, cal=cal)
        came = []
        for symbol, ms, left, net in zip(*(table[name].to_pylist() for name in ("symbol", "decision_ms", "exit_ms", "net_bps"))):
            if not math.isfinite(net):
                came.append(math.inf)
                continue
            a, b = np.searchsorted(minutes[symbol][0], (ms, left + 1))
            came.append(float(minutes.received[symbol][a:b].max()))
        return table.append_column("received_ms", [came])
    book.look(now_ms, results)
    return prepare(book, book.folder, None, now_ms // HOUR_MS * HOUR_MS)


def decide(book, hour_ms, border_ms, fires, features, symbols, account, closes):
    """Every coin of this hour by the exam's own code, all signals written down, and then the account's one choice over all of them. fires: {coin: its signals}; features: {coin: its
    row}; account: cash, held (its open trades), share, and closed: the coins it may not enter now, or None when it may open nothing. Returns (one receipt a coin, the trades to
    open in their order: [(place of the receipt, signal, action, what the position keeps)])."""
    month = book.month(hour_ms)
    if month is None or month["border_ms"] != border_ms:
        raise ValueError("the month changed under this hour")
    policy, lines = month["policy"], month["policy"]["approved"]["lines"]
    rows, wanted, signals, fault = [], [], {}, book.fault(hour_ms)
    for symbol in symbols:
        mine = []
        for fire in fires.get(symbol, ()):
            place, why = approved.line_of(policy["approved"], fire, fire["market"], fire["busy30"])
            if why or place == fire["line"]:
                numbers = {name: float(engine_model.KEPT(fire[name])) if isinstance(fire.get(name), (int, float)) else None for name in ("expected_cost_bps", "stop_bps", "day_usd")}
                mine.append({**fire, **numbers})
        row = engine_policy.decide(month["runtime"], {"symbol": symbol, "decision_ms": hour_ms, "features": features.get(symbol), "fires": mine,
                                                      "market": mine[0]["market"] if mine else None, "busy30": mine[0]["busy30"] if mine else None}, book.watch.state)
        scored = {(*approved.key(a), a["side"]): a for a in row["scores"] if "side" in a}
        refused = {approved.key(a): a["reason"] for a in row["refused"]}
        for fire in mine:
            line = lines[fire["line"]]
            action, key = scored.get((*approved.key(fire), fire["side"])), evidence.key_of(line)
            passing = action is not None and action in row["passing"]
            blind = passing and not ((fire["stop_bps"] or 0) > 0 and fire["day_usd"] is not None and fire["day_usd"] >= 0)
            why = fault or refused.get(approved.key(fire)) or ("its stop or hourly volume is missing" if blind else None) or (None if passing else row["skip_reason"] or "refused by the model")
            signals[key, symbol, fire["side"]] = [action["score_bps"] if action else None, fire["expected_cost_bps"], why]
            if why is None and account["closed"] is not None and symbol not in account["closed"]:
                wanted.append((len(rows), fire, action, {"symbol": symbol, "side": fire["side"], "key": key, "strategy": line["strategy"], "hold_ms": evidence.hold_ms(line), "from_ms": hour_ms,
                                                         "line": fire["line"], "score_bps": action["score_bps"], "share": account["share"], "stop_bps": fire["stop_bps"], "day_usd": fire["day_usd"]}))
        rows.append({**row, "selected": None, "portfolio": []})
    book.write(hour_ms, month, [[*key, *values] for key, values in signals.items()])
    if not wanted:
        return rows, []
    chosen, reasons = book.admit(hour_ms, account["cash"], account["held"], [one for *_, one in wanted], closes)
    for (place, _, _, one), reason in zip(wanted, reasons):
        if reason:
            rows[place]["portfolio"].append({"line": one["key"], "side": one["side"], "reason": reason[0], "overlap": reason[1]})
    out = []
    for i in chosen:
        place, fire, action, one = wanted[i]
        line = lines[fire["line"]]
        out.append((place, fire, action, {**{name: one[name] for name in ("key", "sigma", "hold_ms", "from_ms")}, "exit_line": line, "coins": line["scope"]["coins"], "border_ms": border_ms}))
    return rows, out
