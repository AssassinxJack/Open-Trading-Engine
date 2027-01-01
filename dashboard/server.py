"""Local dashboard for the OKX desk, with Start/Stop buttons for the Demo and Live bots.

    py dashboard/server.py            # http://127.0.0.1:8770
    py dashboard/server.py --sample   # opens the clearly labelled SAMPLE preview (no API key needed)
    py dashboard_server.py --env live # open on the Live view; Demo is the default

Data comes from Logger's read-only data layer (dashboard_data.py), which reads logs/<env>/decisions.jsonl,
the desk state files and the non-secret parts of settings.json. Optional Demo history refresh uses only
authenticated GET requests.

The dashboard itself never places, changes or cancels an order. Its only actions are starting bot.py as its
own process (with output in logs/<env>_console.log) and leaving it a stop
request. The page shows for Live, Demo and the training whether each runs, since when, its last lines (programs), and
a red line when one ended without being stopped. Those two POSTs are accepted only from this page:
the server binds to 127.0.0.1, checks the Host header (no DNS rebinding) and requires the per-run token that
is embedded in the page, so another website open in your browser cannot start a bot. Live also needs the
typed confirmation LIVE. Everything else answers GET only; any other method gets 405.

While it runs it also starts training by itself when needed (auto_train.py, switch config.AUTO_TRAIN): a process of
its own at low priority that never touches a bot or an order. The page shows how that stands.

With --phone another device on the home network, or over a VPN to it, gets a page that asks for the PIN. With the PIN it can
read the pages for 15 minutes. Before that it gets nothing else. The token and the
Start/Stop buttons are given to the laptop itself alone, and every POST above is refused from anywhere else. One thing
is open to those devices : /api/settings, with a token of its own that opens nothing else and, for every
change, the PIN the operator sets on the desk PC (dashboard/gear_pin.py). It refuses them every key, every link and everything
that touches Live (dashboard/gear_store.blocked), because plain HTTP is not encrypted.
"""
from __future__ import annotations

import argparse
import errno
import gzip
import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from concurrent.futures import Future, wait as wait_for
from copy import copy
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from tools.paths import real_file  # noqa: E402
sys.path[:0] = [str(ROOT)]
import dashboard_data  # noqa: E402
from dashboard_data import (  # noqa: E402
    _CHAMPION_FILE, _desk_file, _desk_log, _last_line, _paper_lab, account_model_label, architecture, closed_result, build_view, env_paths, sample_view)
from dashboard_activity import activity_for, sample_activity, with_steps  # noqa: E402
from engine.learning.compass_windows import UNSEEN_MONTHS  # noqa: E402
from dashboard import compass_steps, data_input, data_sources, engine_view, first_start, gear_pin, gear_store, round_progress  # noqa: E402
from dashboard.market_downloads import MarketDownloads  # noqa: E402
from dashboard.training_page import checkpoint_time, checkpoint_version, training_summary_state  # noqa: E402
from dashboard.worker_view import worker_rows  # noqa: E402
from engine.learning.scheduler_store import read_job  # noqa: E402
from engine.risk import limits  # noqa: E402
import auto_train  # noqa: E402
import config  # noqa: E402
import runlock  # noqa: E402
from state import atomic_write, read_json_object  # noqa: E402

HTML = ROOT / "dashboard" / "index.html"
TRAINING_HTML = ROOT / "dashboard" / "training.html"
GEAR_HTML, GEAR_JS = ROOT / "dashboard" / "gear.html", ROOT / "dashboard" / "gear.js"
PORTABLE = "/api/settings/portable"
STRATEGIES, STRATEGIES_JS = "/api/settings/strategies", ROOT / "dashboard" / "strategy_manager.js"
SETUP_HTML = ROOT / "dashboard" / "setup.html"
SOURCES_JS = ROOT / "dashboard" / "data_sources.js"
PANELS_JS = ROOT / "dashboard" / "engine_panels.js"
PICTURES_JSON = ROOT / "dashboard" / "strategy_pictures.json"
# the one request lifecycle both pages use (index.html and training.html load it from /dashboard-polling.js).
POLLING_JS = r"""// One request and one timer per feed. Hidden tabs stop polling and resume immediately.
function dashboardPoll(url, render, failed, interval) {
  let pending, timer, request, refresh, saved, savedTarget, revision;
  let failures = 0;
  let stopped = false, preparingSince = 0, preparing = false, refreshing = false, older = 0;
  function showRefreshing(active) {
    if (refreshing === active) return;
    refreshing = active;
    wake.onRefreshing?.(active);
  }
  function run(now = false) {
    clearTimeout(timer);
    if (stopped || document.hidden) return;
    if (pending) {
      refresh ||= now;
      return pending;
    }
    const target = typeof url === 'function' ? url() : url;
    if (!target) return;
    preparing = false;
    request = new AbortController();
    const signal = request.signal;
    const deadline = setTimeout(() => request.abort(new Error('Dashboard response took too long')), 12000);
    pending = (async () => {
      try {
        const base = target === savedTarget ? revision : null;
        const response = await fetch(target, {cache:'no-store', signal,
          headers:{'X-Desk-Revision': base || 'full'}});
        signal.throwIfAborted();
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        preparing = response.status === 202;
        if (preparing) {
          preparingSince ||= Date.now();
          if (Date.now() - preparingSince >= 12000) {
            preparing = false;
            throw new Error('Dashboard report is still being prepared');
          }
          wake.onPreparing?.();
          return;
        }
        preparingSince = 0;
        older = Number(response.headers?.get('X-Desk-Older')) || 0;
        let data = await response.json();
        if (base && response.headers?.get('X-Desk-Delta') === base) {
          const merged = {...saved, ...data.changed};
          for (const key of data.removed) delete merged[key];
          data = merged;
        }
        signal.throwIfAborted();
        if (!data || typeof data !== 'object' || Array.isArray(data) || data.error) {
          throw new Error(data?.error || 'Invalid dashboard response');
        }
        render({...data});
        wake.onOlder?.(older);
        saved = data;
        savedTarget = target;
        revision = response.headers?.get('X-Desk-Revision');
        failures = 0;
        showRefreshing(false);
        return true;
      } catch (error) {
        if (!stopped && !document.hidden && signal.reason?.name !== 'AbortError') {
          if (++failures >= 2 || wake.failImmediately) {
            showRefreshing(false);
            failed?.(error);
          }
        }
        return false;
      }
    })().finally(() => {
      clearTimeout(deadline);
      pending = request = null;
      const again = refresh;
      refresh = false;
      if (!stopped && !document.hidden) {
        if (again) return run();
        timer = setTimeout(run, preparing || older || failures === 1 ? 750 : interval);
      }
    });
    return pending;
  }
  function visibility() {
    if (document.hidden) {
      clearTimeout(timer);
      preparingSince = 0;
      failures = 0;
      request?.abort();
    } else {
      if (saved) showRefreshing(true);
      run(true);
    }
  }
  document.addEventListener('visibilitychange', visibility);
  const wake = () => run(true);
  wake.invalidate = () => { request?.abort(); return run(true); };
  wake.stop = () => {
    stopped = true;
    clearTimeout(timer);
    request?.abort();
    document.removeEventListener('visibilitychange', visibility);
    showRefreshing(false);
  };
  run();
  return wake;
}
dashboardPoll.version = 3;

// The focus belongs to one control of one account. Is that account gone, then the focus is gone: never on another one's button.
const dashboardFocusKey = el => JSON.stringify([el.tagName, el.id, el.getAttribute('onclick'), el.getAttribute('href'), {...el.dataset},
  el.closest('[data-acct]')?.dataset.acct, el.tagName === 'SUMMARY' && el.textContent]);
// Updating a neighboring status field should leave an unchanged panel's DOM alone.
function dashboardStatusHtml(el, html, version = html) {
  if (el.statusHtml === version) return;
  const focused = document.activeElement;
  const key = el.contains(focused) && el !== focused && dashboardFocusKey(focused);
  el.innerHTML = html;
  el.statusHtml = version;
  if (key) {
    const same = [...el.querySelectorAll('button,a,summary,tr[data-acct]')].filter(control => dashboardFocusKey(control) === key);
    if (same.length === 1) same[0].focus({preventScroll:true});
  }
}
"""
REPORT_MAX = 2_000_000   # at most the last this many bytes of a report the training page opens
RESTART_EXIT = 3   # The dashboard exited for a tray restart.
FONTS = ROOT / "dashboard" / "fonts"   # the page's own fonts (SIL Open Font License): a PC's settings never change them
FONT_TYPES = {".woff2": "font/woff2", ".ttf": "font/ttf"}
FONT_NAME = re.compile(r"[A-Za-z0-9_-]+\.(?:woff2|ttf)")   # a plain file name: no folder, no ".."
ENVS = ("demo", "live")
DEFAULT_PORT = 8770
CONSOLE_MAX = 20_000_000   # a bot's console log above this size is kept once as <env>_console_old.log at its next start
TAIL = 20                  # lines of each program's output on the page
COLLECTOR = "liquidations"   # tools/collect_liquidations.py, run like Live and Demo (its runlock name)
CODE = {"live": ("bot.py", "live_inputs.py", "assist.py"),   # a bot started before these changed runs old code
        "demo": ("tools/paper_lab.py", "live_inputs.py", "assist.py"), COLLECTOR: ("tools/collect_liquidations.py",)}


def console_log(env: str, root: Path = ROOT) -> Path:
    return Path(root) / "logs" / f"{env}_console.log"


def run_file(env: str, root: Path = ROOT) -> Path:   # when this dashboard last started and stopped it
    return runlock.lock_path(env, root).with_name(f"{env}_run.json")


def _read_json(path: Path) -> Dict[str, Any]:
    return read_json_object(Path(path), default={})


def tail(path: Path, n: int = TAIL) -> List[str]:
    """The last n lines of a text file, read from its end only."""
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, fh.seek(0, 2) - 16_384))
            return fh.read().decode("utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def _held(path: Path) -> bool:
    """a lock probe for a status read: no lock file means nobody holds it, and none is created."""
    return Path(path).exists() and runlock.is_locked(path)


STARTED_MS = int(time.time() * 1000)   # when this dashboard process started


REFUSED = "Config error: "   # how a bot says that it would not start; it traded nothing, so that is no crash
_last_stops: Dict[str, Any] = {}


def _ended(env: str, root: Path, run: Dict[str, Any], log: List[str]) -> Dict[str, Any]:
    """{off_ms, refused}: since when a bot that is off is off, and why its last start was refused. A refused start writes a new
    run file, so the stop before it stands only in the bot's own log."""
    at = max((i for i, line in enumerate(log) if line.startswith("==== started")), default=-1)
    why = next((line[len(REFUSED):] for line in log[at + 1:] if line.startswith(REFUSED)), None)
    off = run.get("stop_ms")
    if off is None and env in ENVS:
        path = root / "logs" / ("live" if env == "live" else "paper_lab/logs/demo") / "decisions.jsonl"
        off = _last_line(path, b'"event": "stopped"', lambda e: e.get("module") == "RUNNER" and e.get("event") == "stopped",
                         64 << 20, _last_stops).get("ts_ms")
    return {"off_ms": off, "refused": {"at_ms": run.get("started_ms"), "why": why} if why else None}


def programs(root: Path = ROOT, now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """Live, Demo and Training run without windows. For each: running or not, since when, the last lines it
    printed, and died: it ended without being stopped (Live and Demo: started here, no Stop since; the training: its job
    ended before it finished and no new try is planned yet). old_code: a running bot started before its code
    files last changed (it still runs the old version); next_ms: when a stopped training tries again. a download
    (download_binance.py), once one ran here: what it fetches and how many files of all are done."""
    root, now_ms = Path(root), int(time.time() * 1000) if now_ms is None else now_ms
    out = []
    for env, name in (("live", "Live"), ("demo", "Demo"), (COLLECTOR, "Liquidation collector")):   # the collector
        running, run = _held(runlock.lock_path(env, root)), _read_json(run_file(env, root))
        try:
            since = int(runlock.pid_path(env, root).stat().st_mtime * 1000) if running else None
        except OSError:
            since = None
        sources = (real_file(root / name) for name in CODE[env])
        code = max((int(f.stat().st_mtime * 1000) for f in sources if f.exists()), default=0)
        started, log = int(run.get("started_ms") or 0), tail(console_log(env, root))
        ended = {} if running else _ended(env, root, run, log)
        out.append({"id": env, "name": name, "running": running, "since_ms": since, "log": log, **ended,
                    "died": not running and bool(started) and not run.get("stop_ms") and not ended["refused"] and now_ms - started > 60_000,
                    "old_code": bool(since) and code > since})
    st, running = training_summary_state(auto_train.status_file(root)), _held(auto_train.lock_file(root))
    state = st.get("state")
    stopped = not running and (state in ("running", "stopped") or (
        state == "failed" and (st.get("verdict") or {}).get("message") == auto_train.STOPPED))
    waiting = not running and (stopped or state in ("failed", "deferred"))
    again, prog = auto_train.next_try(st) if waiting else None, auto_train.replay_progress(root)
    fresh = running and st.get("state") == "running"   # a held lock with an old status: never its time or coins
    out.append({"id": "training", "name": "Training", "running": running,
                "since_ms": int(st["started_s"] * 1000) if fresh and st.get("started_s") else None,
                "log": tail(Path(st["log"])) if st.get("log") else [], "died": bool(stopped) and not again,
                "next_ms": int(again * 1000) if again else None,
                "coins": "starting, no round recorded yet" if running and not fresh
                else f"{prog[0]} of {prog[1]} coins done" if prog and (running or waiting) else None})
    out.append({"id": "tray", "name": "Tray icon (start, stop, restart, dashboard log)", "running": _held(runlock.lock_path("tray", root)),
                "since_ms": None, "log": [], "died": False})
    dl, running = _read_json(root / "state" / "download.json"), _held(root / "state" / "download.lock")
    if dl or running:   # a download (download_binance.py, by hand, by the round or by a session)
        done = f"{dl.get('done', 0)} of {dl.get('total', 0)} files" if dl.get("total") else ""
        out.append({"id": "download", "name": "Download", "running": running,
                    "since_ms": dl.get("started_ms") if running else None, "log": tail(root / "logs" / "download_console.log"),
                    "died": not running and dl.get("state") == "running",   # it ended without saying how
                    "coins": " · ".join(x for x in (dl.get("what"), done, dl.get("label") and f"now {dl['label']}") if x)
                    if running else None})
    return out


# Account starts use the Demo account's coins, and model picks use the Live model-pick list.


REPORT_UNSEEN_S = 5   # a finished report nobody collected counts as new this long
REPORT_WAIT_S, REPORT_KEPT_S = 2, 180   # short: a browser has six connections, and Stop needs one; as old as the engine map may be and still count as fresh
TRAINING_CACHE_S = 60   # training_page.build costs about 2.6 s of CPU; every open page asks each minute
_training_memo: Dict[str, tuple] = {}
_training_lock = threading.Lock()
_farm_memo: Dict[Path, tuple] = {}
_farm_lock = threading.Lock()
_worker_progress_memo: Dict[Path, tuple] = {}
_worker_progress_lock = threading.Lock()


# These program names are the subprocess entry points used by auto_train's
# research and closing steps. We only check stages already admitted by the reader.
_TRAINING_PROGRAM = {
    "boosters": "boosters", "blend": "blend", "forest": "online_forest",
    "walk-forward": "walk_forward", "adaptation": "adaptation", "random entries": "random_entry",
    "input months": "input_months", "attribution": "attribution", "situation map": "situation_map",
    "loss review": "loss_review", "strategy search": "evolve", "situation switch": "switch",
    "fragility": "fragility", "executable view": "executable", "cow replay": "outcomes",
    "cow milker": "cow_estimate", "cow settings": "cow_settings", "adaptive exit": "adaptive_exit",
    "in-position": "inposition", "opposite exit": "opposite_exit", "demo exits": "demo_exits",
    "strategy selector": "strategy_selector", "selector drift": "drift_watch", "tune": "tune",
    "factorial": "factorial", "final exam": "final_exam", "bootstrap": "bootstrap",
    "demo_feedback": "demo_feedback", "evidence": "evidence", "checks": "checks",
    "experience": "experience", "model register": "model_register", "ledger": "ledger",
    "prune_tables": "prune_tables", "cycle": "cycle", "forecast": "add_timesfm", "test": "champion_test",
}
_training_process_lock = threading.Lock()
_training_process_cache: tuple = (0.0, [])


def _training_processes() -> tuple:
    """Return a brief local read-only snapshot of Python process identities."""
    global _training_process_cache
    if os.name != "nt":
        return 0.0, []
    with _training_process_lock:
        now = time.time()
        if 0 <= now - _training_process_cache[0] < 15:
            return _training_process_cache
        try:
            command = (
                "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
                "Get-CimInstance -ClassName Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | "
                "ForEach-Object { @{pid=$_.ProcessId; parent=$_.ParentProcessId; "
                "started=([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds()/1000; "
                "command=$_.CommandLine} } | ConvertTo-Json -Compress"
            )
            got = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                 timeout=2, check=True, capture_output=True, encoding="utf-8",
                                 creationflags=subprocess.CREATE_NO_WINDOW)
            items = json.loads(got.stdout)
            if isinstance(items, dict):
                items = [items]
        except (OSError, ValueError, subprocess.SubprocessError):
            items = []
        _training_process_cache = (now, items if isinstance(items, list) else [])
        return _training_process_cache


def _windows_argv(line: str) -> List[str]:
    """Split a command line as the Microsoft C runtime builds a Python process's sys.argv."""
    # shortcut: argv[0] uses the same rules, not the CRT's program-name rules; only script and option tokens are read.
    args, chars, quoted, slashes, pending, i = [], [], False, 0, False, 0
    while i < len(line):
        c = line[i]
        if c == "\\":
            slashes += 1
        elif c == '"':
            chars.append("\\" * (slashes // 2))
            if slashes % 2:
                chars.append('"')
            elif quoted and line[i + 1:i + 2] == '"':
                chars.append('"')
                i += 1
            else:
                quoted = not quoted
            slashes, pending = 0, True
        elif c in " \t" and not quoted:
            chars.append("\\" * slashes)
            if pending or slashes:
                args.append("".join(chars))
            chars, slashes, pending = [], 0, False
        else:
            chars.append("\\" * slashes + c)
            slashes, pending = 0, True
        i += 1
    if pending or slashes:
        args.append("".join(chars) + "\\" * slashes)
    return args


def _named_roots(args: List[str]) -> set:
    """Each root a command names, resolved; None for a missing, empty, abbreviated or relative one.
    The process list carries no working directory, so a relative root cannot be resolved for the child."""
    roots = set()
    for i, arg in enumerate(args):
        flag, joined, value = arg.partition("=")
        if not flag.startswith("--r") or not "--root".startswith(flag):
            continue
        if not joined:
            value = args[i + 1] if i + 1 < len(args) else ""
        trusted = flag == "--root" and not value.startswith("-") and Path(value).is_absolute()
        roots.add(Path(value).resolve() if trusted else None)
    return roots


def training_stage_processes(root: Path, view: Dict[str, Any], *, outcome_work=None) -> Dict[str, float]:
    """Confirm a reported stage independently of how long its output has been quiet."""
    stages = {name: _TRAINING_PROGRAM[name] for name, row in view.get("stages", {}).items()
              if name in _TRAINING_PROGRAM and row.get("state") == "running"}
    if not stages:
        return {}
    status = training_summary_state(auto_train.status_file(root))
    started, dispatch = view.get("started_s"), status.get("dispatch_id")
    if (status.get("state") != "running" or status.get("started_s") != started
            or not isinstance(started, (int, float)) or not isinstance(dispatch, str)
            or not re.fullmatch(r"full_round:[0-9a-f]{64}", dispatch)):
        return {}
    job = read_job(root, dispatch) or {}
    lease, attempt = job.get("lease"), job.get("attempts")
    if (job.get("id") != dispatch or job.get("state") != "running" or not isinstance(lease, dict)
            or lease.get("worker") != "local" or type(attempt) is not int or attempt < 1):
        return {}
    seen, processes = _training_processes()
    ends = lease.get("expires_s")
    if not isinstance(ends, (float, int)) or not started <= seen <= ends:
        return {}

    def arguments(row):
        return _windows_argv(row.get("command") or "")

    def option(args, name):
        return next((value for flag, value in zip(args, args[1:]) if flag == name), None)

    def script(args):
        return next((Path(arg) for arg in args[1:] if arg.lower().endswith(".py")), Path())

    root = root.resolve()
    frozen_home = auto_train.frozen_round.home(root).resolve()
    parents = {}
    for row in processes:
        args, born = arguments(row), row.get("started")
        if (not isinstance(born, (float, int)) or not started - 60 <= born <= started + 2
                or "--job" not in args or option(args, "--job-id") != dispatch or option(args, "--attempt") != str(attempt)
                or _named_roots(args) != {root}):
            continue
        entry = script(args)
        if entry.is_absolute() and entry.name.lower() == "auto_train.py":
            base = entry.parent.resolve()
            pin = status.get("round_pin")
            if (not pin and base == root) or (base.parent == frozen_home and (not pin or base.name == pin)):
                parents[row["pid"]] = base
    process_rows = {row["pid"]: row for row in processes}
    checked = {}
    for row in processes:
        born = row.get("started")
        if not isinstance(born, (float, int)) or not started <= born <= seen:
            continue
        parent_id, base = row.get("parent"), None
        for _ in range(8):
            ancestor = process_rows.get(parent_id, {})
            parent_born = ancestor.get("started")
            if not isinstance(parent_born, (float, int)) or not started - 60 <= parent_born <= born:
                break
            if base := parents.get(parent_id):
                break
            parent_id = ancestor.get("parent")
        if base is None:
            continue
        args = arguments(row)
        # A child aimed at another root is not this round's work; legacy children without a root flag use the job's cwd.
        if (named := _named_roots(args)) and named != {root}:
            continue
        entry = script(args)
        for stage, program in stages.items():
            boundary = view["stages"][stage].get("started_s")
            if (entry == base / "tools" / f"{program}.py" and (boundary is None or born >= boundary - 2)
                    and (stage != "cow replay" or "--cow-table" in args)):
                checked[stage] = seen
                if stage == "cow replay" and outcome_work is not None and view["stages"][stage].get("outcome_progress_dir"):
                    from tools.training_page import exit_coin_work

                    outcome_work.update(exit_coin_work(root, view["stages"][stage], row, process_rows, seen))
    return checked


def dashboard_warnings(root: Path, farm: Dict[str, Any], progs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from dashboard import stands_still
    from dashboard_data import desk_warnings

    warnings = stands_still.warnings(root, progs)   # here and not in data.py: that file is part of the workers' release
    for warning in desk_warnings(root, {"worker_farm": farm}, progs):
        if "work hours Worker_local" in warning["text"]:
            warning = {**warning, "text": warning["text"].replace("work hours Worker_local", "recorded pool work hours Worker_local", 1)}
        if warning["key"] == "round_hung" and warning["text"].startswith("Training has shown no progress for "):
            text = warning["text"].replace(
                "Training has shown no progress", "Training's watched status and log files have been quiet", 1
            )
            warning = {**warning, "text": text.split(". It is not restarted", 1)[0] + ". The round is still running."}
        if warning["key"] == "live_off":   # a fact, never an urge to start real money again
            warning = {**warning, "text": "Live ended by itself, without a Stop. Open positions keep their stops on OKX, but nobody moves them: check OKX."}
        warnings.append({**warning, "text": warning["text"].replace("again from the header", "again on the Trading page")})
    return sorted(warnings, key=lambda w: w["level"])


WORKER_DISPLAY = "state/worker_display.json"   # display only, written by the operator's page; nothing else reads it
WORKER_ROLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
WORKER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,23}")
WORKER_ICONS = ("laptop", "desktop")
_worker_display_lock = threading.Lock()


def worker_display(root: Path) -> Dict[str, Dict[str, str]]:
    """{role: {name, icon}} the operator chose; entries that do not validate are left out."""
    saved = read_json_object(Path(root) / WORKER_DISPLAY, default={}) or {}
    return {role: {"name": row["name"], "icon": row["icon"]} for role, row in saved.items()
            if isinstance(role, str) and WORKER_ROLE.fullmatch(role) and isinstance(row, dict)
            and isinstance(row.get("name"), str) and WORKER_NAME.fullmatch(row["name"]) and row.get("icon") in WORKER_ICONS}


def training_farm(root: Path) -> Dict[str, Any]:
    """Refresh the shared worker receipts without building the Training report."""
    from tools.training_page import training_workers
    if not _farm_lock.acquire(blocking=False):   # other views can use the last receipts while the scan runs
        kept = _farm_memo.get(root)
        return kept[1] if kept else {}
    try:
        kept = _farm_memo.get(root)
        topology = _topology(root)   # a changed worker topology expires the receipts at once
        if kept and kept[2] == topology and time.monotonic() - kept[0] < TRAINING_CACHE_S:
            return kept[1]
        try:
            farm = training_workers(root)
        except (OSError, ValueError, TypeError, KeyError):
            farm = kept[1] if kept else {}
        _farm_memo[root] = (time.monotonic(), farm, topology)
        return farm
    finally:
        _farm_lock.release()


def with_worker_rows(root: Path, farm: Dict[str, Any]) -> Dict[str, Any]:
    """The farm view plus the one worker list both pages show."""
    from tools.training_page import current_training

    farm = {**farm, "worker_display": worker_display(root)}

    status, current = current_training(root)
    step = (status or {}).get("step")
    try:
        rows = worker_rows(farm, training_held=current, training_known=status is not None,
                           step=compass_steps.words(step)[0] if isinstance(step, str) else None)
    except (TypeError, ValueError, KeyError, AttributeError):
        rows = None
    return {**farm, "workers": rows}


def _topology(root: Path):
    """the controller's key of the validated worker membership (None without worker code or profile)."""
    try:
        from tools.worker_farm import controller
        return controller.topology(root)
    except Exception:  # noqa: BLE001  no worker code: no topology to follow
        return None


def training_built(root: Path) -> Dict[str, Any]:
    """Share a snapshot until its published inputs change or its time-based rollups expire."""
    from tools import training_page
    with _training_lock:
        kept = _training_memo.get(str(root))
        status = training_summary_state(root / "state" / "auto_train.json")
        files = {}
        for folder in ("logs/training", "logs/checks", "models", "models/arf", "models/tuned", "models/rl"):
            try:
                with os.scandir(root / folder) as entries:
                    for entry in entries:
                        if entry.name.endswith((".json", ".jsonl", ".log", ".md", ".txt", ".sqlite", ".sqlite3", ".sqlite3-wal")):
                            st = entry.stat()
                            files[folder, entry.name] = st.st_size, st.st_mtime_ns, st.st_ctime_ns
            except OSError:
                continue
        state = ("auto_train_round.json", "bench.json", "download.json", "learning_poll.json", "jobs.json",
                 "scheduler.sqlite3", "scheduler.sqlite3-wal")
        # A quiet archive refresh can lose its measured ETA without a status-file write.
        archive_eta_reason = (training_page.round_progress(root, status).get("eta_reason")
                              if status.get("step") == training_page.COMPASS_ARCHIVES else None)
        gate = (_topology(root), files, checkpoint_version(root / "state" / "auto_train.json"),
                _stamp(root / "data" / "desk.db"), _stamp(root / "data" / "desk.db-wal"),
                tuple(_stamp(root / "state" / name) for name in state),
                _stamp(root / "logs" / "paper_lab" / "version_trace.json"), archive_eta_reason,
                *(status.get(k) for k in ("started_s", "dispatch_id", "state", "step")))
        if not kept or kept[2:] != (gate,) or time.monotonic() - kept[0] >= TRAINING_CACHE_S:
            from dashboard.b407_deployment import attach
            kept = (time.monotonic(), attach(root, training_page.build(root, worker_farm=training_farm(root))), gate)
            _training_memo[str(root)] = kept
        return kept[1]


def training_worker_progress(root: Path) -> Dict[str, Any]:
    from tools.worker_farm import controller

    with _worker_progress_lock:
        reading = controller.validated(root)
        farm, refused = reading
        stamp = ((farm or {}).get("stamp"), tuple(sorted((farm or {}).get("peers", {}).items())), refused)
        kept = _worker_progress_memo.get(root)
        if kept and kept[1] == stamp and time.monotonic() - kept[0] < 5:
            return kept[2]
        report = {**controller.training_status(root, reading, include_parts=True),
                  "coordinator": controller.roles(root, reading)[0], "profile_refused": refused is not None}
        _worker_progress_memo[root] = (time.monotonic(), stamp, report)
        return report


WORKERS_PAUSED = "Workers paused: Training runs on this PC only. Press Resume workers after you set them up again."


def workers_state(root: Path) -> Optional[str]:
    """"on" or "paused" from state/worker_farm.json's "enabled"; None when no valid worker profile exists."""
    try:
        farm = json.loads((Path(root) / "state" / "worker_farm.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    on = farm.get("enabled") if isinstance(farm, dict) else None
    return None if not isinstance(on, bool) else "on" if on else "paused"


def workers_pause(root: Path, pause: bool) -> Tuple[int, str]:
    """the operator's Pause / Resume workers. Flips only "enabled" in state/worker_farm.json, every other byte kept;
    the controller's strict key check puts who and when in state/worker_pause.json. The next dispatch sees it; a job a
    desktop holds finishes or retires by its deadline; a round is never stopped or started from here.  farm atomic:
    the change is made under the controller's profile guard, so when Pause returns no lease is published after it, and
    no Prefect session asked for before it starts.  farm session: 200 only once no stale session ticket is left;
    else 409, the profile already changed, and a second press withdraws it."""
    from state import atomic_write
    from tools.worker_farm import controller
    p = Path(root) / "state" / "worker_farm.json"
    try:
        with controller.guard(root):
            if workers_state(root) is None:
                return 409, "No workers set up: there is no valid worker profile to pause or resume."
            text = p.read_text(encoding="utf-8")
            new, n = re.subn(r'("enabled"\s*:\s*)(?:true|false)', lambda m: m.group(1) + ("false" if pause else "true"),
                             text)
            if n != 1 or json.loads(new) != {**json.loads(text), "enabled": not pause}:
                return 409, "No workers set up: the worker profile could not be changed safely."
            if new != text:
                atomic_write(p, new)
            #  farm session: each press withdraws every session the profile no longer asks for (also one an earlier
            # press could not), and says done only once none is left
            left = controller.withdraw_sessions(root, controller.validated(root), held=True)
            note = Path(root) / "state" / "worker_pause.json"
            if pause:
                atomic_write(note, json.dumps({"since_ms": int(time.time() * 1000), "by": "owner"}))
            else:
                note.unlink(missing_ok=True)
    except BlockingIOError:
        return 409, "Workers busy: a job is being handed out right now. Press the button again in a moment."
    if left:
        names = ", ".join(controller.NAMES.get(role, role) for role in left)
        return 409, (f"Workers {'paused' if pause else 'resumed'}, but not confirmed: the old Prefect session of the "
                     f"{names} could not be withdrawn (its ticket is held open on the share), so it could still start. "
                     "Press the button again in a moment.")
    return (200, WORKERS_PAUSED) if pause else (
        200, "Workers resumed: the next dispatch may hand Training work to the desktops again.")


def paper_accounts(root: Path) -> List[Dict[str, Any]]:
    """Live copies no Demo account by name (tools/live_copy.account refuses every one), so Start's by-name list
    is always empty. Live takes a Demo account only as its exact variant (Put on Live)."""
    return []


def why_not_live(root: Path, name: str) -> str:
    """the plain reason a Demo account is not offered to Live, for the Put on Live refusal."""
    a = next((x for x in _read_json(Path(root) / "logs" / "paper_lab" / "board.json").get("accounts") or []
              if isinstance(x, dict) and x.get("name") == name), None)
    if a is None:
        return "it is not on Demo's board now"
    from tools import live_copy
    return live_copy.account(Path(root) / "logs" / "paper_lab", name)[1] or "Live cannot copy it now"


def refuse_for_live(root: Path, report: Dict[str, Any]) -> Dict[str, Any]:
    """The exact Demo variants, and the saved approval, with the accounts that need attention refused by name."""
    from dashboard.data import live_refusals

    why, saved = live_refusals(root), report.get("saved_approval")
    for row in filter(None, (*report["variants"], report.get("selected"))):
        if why.get(row["label"]):
            row["admission"] = {"allowed": False, "reason": why[row["label"]]}
    if saved and why.get(saved.get("label")):
        saved.update(allowed=False, reason=why[saved["label"]])
    return report


APPROVE_AGAIN = "Live needs your approval again for this model: use Put on Live once more under Saved models."


def approve_again(saved: Dict[str, Any]) -> bool:
    """A Compass model put on Live before approvals recorded which strategies are off: Live opens nothing with it."""
    model = saved.get("saved_model") or {}
    return model.get("kind") == "compass" and model.get("model") not in (saved.get("approved_off") or {})


def remove_account(root: Path, lab: Path, body: Any, who: str) -> Tuple[int, str]:
    """The operator deletes one paper account. Only the request is written here; Demo closes and archives it."""
    from engine.demo import account_removal
    from tools import paper_book

    if not isinstance(body, dict) or body.keys() != {"name", "since_ms", "confirm"} or body["confirm"] is not True:
        return 400, "Not deleted: the confirmation is missing."
    accounts = (paper_book.projection(lab / "lab.json") or {}).get("accounts") or []
    account = next((a for a in accounts if a.get("name") == body["name"] and a.get("since_ms") == body["since_ms"]), None)
    if account is None:
        return 404, "Not deleted: this exact account is not in Demo's books now. Look again."
    if why := account_removal.blocked(root, accounts, account):
        return 409, f"Not deleted. {why}"
    held = len(account.get("positions") or ())
    said = f"delete asked: {held} open paper position{'' if held == 1 else 's'}, {account.get('trades', 0)} closed trades"
    with gear_store.logged(root, who, "accounts", account["name"], None, said, "action"):
        account_removal.ask(root, account, who)
    running = _held(runlock.lock_path("demo", root))
    return 200, (f"{account['name']} is being deleted. It takes no new trades" + (f", and Demo closes its {held} open paper position{'' if held == 1 else 's'} at the current price" if held else "")
                 + (". This takes a few seconds." if running else ". Demo is off now, so this happens when Demo starts again.") + " Its history stays in the archive.")


def paper_exits(root: Path) -> str:
    """the paper lab's closed result per strategy on the 1-hour and the 15-minute exit (its plain 10x accounts), shown next to Live's exit choice. Empty without the paper lab's board."""
    accts = {a.get("name"): a for a in _read_json(Path(root) / "logs" / "paper_lab" / "board.json").get("accounts") or []}

    def one(name: str) -> str:
        result, trades = closed_result(accts.get(name) or {})
        return "—" if result is None else f"{result:+.1f}% ({trades})"
    if not accts:
        return ""
    return "Paper, closed trades, 1 hour / 15 min (trades): " + ", ".join(
        f"{s} {one(f'{s} fut 10x')} / {one(f'{s} 15m fut 10x')}" for s in ("breakout", "accel"))


ENTRY_NAMES = {"market": "at the market", "limit1": "limit 1 min", "limit5": "limit 5 min"}
PICK_EXITS = {"1H": "atr_1u", "15m": "atr_15m", "5m": "atr_5m"}   # a Demo account's candle size -> Live's exit rule
KINDS = {"lgb": "LightGBM", "xgb": "XGBoost", "blend": "LightGBM + XGBoost blend"}
_versions: Dict[tuple, Optional[str]] = {}   # a model file is hashed once per change, not at every page poll
_ready: Dict[tuple, tuple] = {}              # and loaded once per version, to say whether it is ready


def _model_version(path: Path) -> Optional[str]:
    import assist
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _versions:
        _versions[key] = assist.model_version(path)
    return _versions[key]


def pick_version(root: Path, file: str, champion: Optional[str] = None) -> Optional[str]:
    """a picked model's version: its file's (assist.model_version), and for a blend also its champion file's."""
    parts = [_model_version(Path(root) / f) for f in (file, champion) if f]
    return None if None in parts else "+".join(parts)   # type: ignore[arg-type]


def model_ready(root: Path, spec: Dict[str, Any], version: str) -> tuple:
    """Cache the supported strategies or load error using Demo's model loader."""
    key = (str(root), spec.get("kind"), spec.get("path"), spec.get("champion"), version)
    if key not in _ready:
        try:
            from tools import paper_lab
            got, why = paper_lab.load_challenger(dict(spec), Path(root))
        except Exception as e:  # noqa: BLE001  not ready, with the reason
            got, why = None, f"{type(e).__name__}: {e}"[:120]
        _ready[key] = (tuple(got[1]), None) if got is not None else ((), why or "it does not load")
    return _ready[key]


def live_picks(root: Path) -> Dict[str, Any]:
    """List ready Demo models and their supported strategy and account choices for Live."""
    from config import LEVERAGES, STRATEGY_CHOICES
    folder, champion = Path(root) / "logs" / "paper_lab", f"models/{_CHAMPION_FILE}"
    from tools import paper_book

    lab, board = paper_book.projection(folder / "lab.json"), _read_json(folder / "board.json")
    vals = {r.get("name"): r for r in board.get("accounts") or [] if isinstance(r, dict)}
    models: Dict[tuple, Dict[str, Any]] = {}
    for a in lab.get("accounts") or []:
        if not isinstance(a, dict) or a.get("blown") or a.get("retiring") \
                or a.get("drain_only") or a.get("model_closed") \
                or a.get("market") != "fut" or a.get("strategy") not in STRATEGY_CHOICES \
                or a.get("bar") not in PICK_EXITS or a.get("lev") not in LEVERAGES:
            continue
        name, s = str(a.get("name") or ""), a["strategy"]
        if a.get("model") is True:
            spec = ({"path": str(a.get("model_path") or ""), "kind": a.get("model_kind") or "lgb",
                     "champion": a.get("champion_path")} if a.get("challenger")
                    else {"path": champion, "kind": "lgb", "champion": None})
        elif name == f"{s} fut {a['lev']}x":   # the plain account: every signal of the strategy, no model
            spec = None
        else:
            continue   # an account with its own filters (crowd, brake, limit, Cow,...) is no model pick
        key = (spec["kind"], spec["path"], spec["champion"]) if spec else ()
        m = models.get(key)
        if m is None:
            m = models[key] = {"id": "none", "file": None, "kind": None, "champion": None, "label": "no model",
                               "version": None, "proven": False, "exam": None, "available": True, "strategies": []}
            if spec:
                exam = _read_json((Path(root) / spec["path"]).with_suffix(".json")).get("final_exam") or {}
                tag = account_model_label(a).split(" · ")[0]
                m.update(id="|".join(filter(None, (spec["kind"], spec["path"], spec["champion"]))), file=spec["path"],
                         kind=spec["kind"], champion=spec["champion"],
                         label="champion LightGBM" if spec["path"] == champion and spec["kind"] == "lgb"
                         else f"{KINDS.get(spec['kind'], spec['kind'])} {tag}",
                         version=pick_version(root, spec["path"], spec["champion"]),
                         proven=not a.get("unproven") and exam.get("passed") is True,
                         exam="final exam passed" if exam.get("passed") is True else
                         "final exam failed" if exam else "no final exam")
                knows, why = model_ready(root, spec, m["version"]) if m["version"] else ((), "its model file is missing")
                m["knows"] = list(knows)
                if why:
                    m.update(available=False, why=f"not ready: {why}")
        if any(r["strategy"] == s for r in m["strategies"]) or (m["file"] and s not in m.get("knows", ())):
            continue
        v = vals.get(name) or {}
        result, trades = closed_result(v)   # closed trades only, over its whole history
        m["strategies"].append({"strategy": s, "account": name, "leverage": int(a["lev"]),
                                "exit_rule": PICK_EXITS[a["bar"]], "trades": trades,
                                "result_pct": None if result is None else round(result, 2)})
    out = list(models.values())
    for m in out:
        m.pop("knows", None)
    if not any(m["file"] == champion and m["kind"] == "lgb" for m in out):
        out.append({"id": "champion", "label": "champion LightGBM", "available": False, "strategies": [],
                    "why": "not available: Demo runs no account with it now"})
    if not any(m.get("kind") == "blend" for m in out):
        out.append({"id": "blend", "label": KINDS["blend"], "available": False, "strategies": [],
                    "why": "not available: Demo does not run it yet"})
    from tools import live_copy
    return {"models": out, "coins": list(live_copy.LIVE_COINS)}


def _finite(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def dumps(obj: Any) -> bytes:
    """The page's JSON. NaN and Infinity go as null: Python would write them, the browser refuses the whole reply, and
    a forecast can contain a non-finite value."""
    try:
        return json.dumps(obj, default=str, allow_nan=False, separators=(",", ":")).encode()
    except ValueError:
        return json.dumps(_finite(obj), default=str, allow_nan=False, separators=(",", ":")).encode()


def _report_fields(obj):
    fields = {dumps(key): dumps(value) for key, value in obj.items()}
    marks = {key: hashlib.blake2s(value, digest_size=16).digest() for key, value in fields.items()}
    revision = hashlib.blake2s(b"".join(k + marks[k] for k in sorted(marks)), digest_size=16).hexdigest()
    return fields, marks, revision


def _report_body(fields):
    return b"{" + b",".join(key + b":" + value for key, value in fields.items()) + b"}"


class _PreparedJson:
    """Encode the shared report in its builder thread, once for all polling tabs."""
    older = None   # when it was made, on the copy a new page gets while the next one is still being built

    def __init__(self, build, *args):
        obj = build(*args)
        self.error = obj.get("error")
        self.fields, self.marks, self.revision = _report_fields(obj)
        self.body = _report_body(self.fields)
        self.zipped = gzip.compress(self.body, compresslevel=1, mtime=0) if len(self.body) >= 1024 else None


def _with_logo(page: bytes) -> bytes:
    return page.replace(b"<!--logo-->", b'<img class="logo" src="/logo.png" alt="">', 1)


@lru_cache(maxsize=8)
def _page_template(path: Path, stamp: tuple) -> bytes:
    return _with_logo(path.read_bytes())


def _page_bytes(path: Path, token: str) -> bytes:
    body = _page_template(path, _stamp(path))
    if token:
        body = body.replace(b"<head>", f'<head>\n<meta name="desk-token" content="{token}">'.encode(), 1)
    return body


def _stamp(path: Path) -> Optional[tuple]:
    try:
        st = path.stat()
        return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except OSError:
        return None


@lru_cache(maxsize=4)
def _status_ready(root: Path, board_stamp: Optional[tuple], bootstrap_stamp: Optional[tuple]):
    from tools import paper_bar
    return paper_bar.ready(root)


def _status_graph(root, env, log_root):
    _, log_dir, _, _, _, _, inst_id = _desk_log(log_root, env)
    return _status_architecture(root, env, log_dir, inst_id)


def _status_architecture(root, env, log_dir, inst_id):
    activity = activity_for(log_dir / "decisions.jsonl", inst_id)
    try:
        return with_steps(architecture(root, env), activity)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def exact_live_variant(root: Path, variant: Any, *, start=False):
    from tools import live_copy

    if not isinstance(variant, dict):
        return None, "Select an exact Demo variant and review its current configuration."
    ident, pin = variant.get("id"), variant.get("fingerprint")
    if (not isinstance(ident, str) or not 1 <= len(ident) <= 180 or not isinstance(pin, str)
            or not re.fullmatch(r"[0-9a-f]{64}", pin)):
        return None, "The exact Demo variant or configuration fingerprint is missing."
    resolve = getattr(live_copy, "start_variant" if start else "new_variant", None)
    project = getattr(live_copy, "launch_projection", None)
    if not callable(resolve) or not callable(project):
        return None, "Exact variant validation is unavailable in this dashboard build."
    try:
        cfg, why = resolve(root, ident, pin)
        projected = project(cfg, root) if isinstance(cfg, dict) else None
        if cfg and live_copy.referenced(cfg):   #  bundle or  selector: Start only from the saved approval
            if start and not live_copy.has_bundle_approval(root, cfg):
                return None, f"Use Put on Live to approve this exact {live_copy.approval(cfg)} before Start."
            projected["bundle_account"] = cfg["bundle_account"]
    except (OSError, KeyError, TypeError, ValueError):
        return None, "The exact Demo configuration could not be verified."
    if not isinstance(cfg, dict):
        return None, why or "The exact Demo variant could not be verified."
    if (not isinstance(projected, dict) or projected.get("policy_id") != pin
            or not all(isinstance(projected.get(key), str) and projected[key]
                       for key in ("name", "strategy", "exit_rule", "entry"))
            or type(projected.get("leverage")) is not int or type(projected.get("opposite")) is not bool
            or not isinstance(projected.get("coins"), list) or not projected["coins"]
            or not all(isinstance(coin, str) and coin.isalnum() for coin in projected["coins"])):
        return None, "The exact variant has no verified Live launch settings."
    return projected, None


class BotControl:
    """Starts bot.py --live without a window (its output: logs/live_console.log) and stops it through a stop request
    so the bot can finish its current round. A PID-checked backstop ends a hung bot. Stops already on OKX stay there.
    Demo starts tools/paper_lab.py instead, every
    strategy on live prices with pretend money; it uses Demo's lock and stop request, so status and stop are the same code.
    the liquidation collector (tools/collect_liquidations.py) runs the same way: no window, its own lock, a stop
    request (never ended hard), and the dashboard starts it when the dashboard starts and it is not running."""

    def __init__(self, root: Path = ROOT, popen: Callable[..., Any] = subprocess.Popen, kill_after_s: float = 90.0):
        self.root, self.popen = Path(root), popen
        self._problem: Tuple[Any, Optional[str]] = (None, None)
        self.kill_after_s = kill_after_s

    def _has_keys(self, env: str) -> Tuple[bool, str, int]:
        """Whether the key is filled in, the exit rule settings.json gives (the dashboard's first choice), and the most
        positions at once, read as the bot reads it (bot.py)."""
        from config import apply_env, is_placeholder, load_settings
        s = apply_env(load_settings(self.root / "settings.json"), env)
        return (not any(is_placeholder(s["okx"].get(k)) for k in ("api_key", "secret_key", "passphrase")),
                s["risk"]["exit_rule"], max(int(s["risk"].get("max_positions", 1) or 1), 1))

    def start_problem(self) -> Optional[str]:
        """Why Start Live would refuse what is saved now, by Start's own checks; None when it would not. For the page and the
        tray, before a Stop. Looked at again every 20 seconds and after each new choice; it never blocks Stop."""
        from config import ConfigError
        from tools import live_copy, live_models

        try:
            saved = live_copy.saved_choice(self.root, strict=True)
            key = live_copy.choice_revision(saved), int(time.time()) // 20
            if self._problem[0] == key:
                return self._problem[1]
            if run := saved.get("saved_model"):
                why = (APPROVE_AGAIN if approve_again(saved) else
                       "The saved model or Live's configuration changed." if live_models.resolve(self.root, run["model"], self._live_model_profile(), run.get("month")) != run
                       else self._refused(run=run))
            elif saved.get("variant"):
                exact, why = exact_live_variant(self.root, saved["variant"], start=True)
                why = why if exact is None else self._refused([exact["name"]])
            elif pick := saved.get("pick"):
                m = next((m for m in live_picks(self.root)["models"] if m["id"] == pick.get("model") and m.get("available")), None)
                why = None if m and saved.get("model_version") in (None, m["version"]) else "Demo does not run the saved model now."
            else:
                why = "Nothing is approved for the next Start."
        except ConfigError as error:
            why = str(error)
        except Exception:  # noqa: BLE001  it must never cost the page its Stop button
            return "The saved approval could not be checked."
        self._problem = key, why
        return why

    def control_status(self) -> Dict[str, Dict[str, Any]]:
        """Current control state from small files and process locks."""
        out = {}
        for env in ENVS:
            try:
                keys, rule, most = self._has_keys(env)
            except Exception:  # noqa: BLE001  unreadable settings.json: say so instead of crashing the page
                keys, rule, most = False, "vast", None
            try:
                last = json.loads(self._last_start(env).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                last = {}
            running = _held(runlock.lock_path(env, self.root))
            out[env] = {"running": running, "keys": keys,   # a request left by a bot that died is not "stopping"
                        "stopping": running and runlock.stop_request_path(env, self.root).exists(), "exit_rule": rule,
                        "last": {k: last.get(k) for k in ("leverage", "exit_rule", "strategy", "entry", "account", "pick", "opposite", "variant")},
                        "max_positions": most, "one_way": limits.MAX_ONE_WAY}
        running = _held(runlock.lock_path(COLLECTOR, self.root))
        out[COLLECTOR] = {"running": running, "stopping": running and runlock.stop_request_path(COLLECTOR, self.root).exists()}
        from dashboard.b407_deployment import deployment
        from engine.decisions import compass_live
        from tools import live_copy

        from engine.demo import fill_sim

        deployed = deployment(self.root)
        nx = _read_json(self._next_path())   # the Demo strategy the operator put on Live, for its next Start
        if nx:
            receipt = live_copy.running_choice(self.root)
            try:
                pid = int(runlock.pid_path("live", self.root).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pid = None
            nx["applied"] = bool(out["live"]["running"] and pid is not None and receipt.get("pid") == pid
                                 and receipt.get("identity") and receipt.get("applied_revision") == live_copy.choice_revision(nx))
            nx.pop("retained", None)
            nx.pop("handoff_id", None)
            nx.pop("previous_choice", None)
            nx.pop("model_history", None)
            if approve_again(nx):
                nx["approve_again"] = APPROVE_AGAIN
            elif over := compass_live.month_over(self.root, nx.get("saved_model") or {}):
                nx["approve_again"] = over
            nx.pop("approved_off", None)
            if not nx.get("saved_model"):
                nx.pop("revision", None)
        out["live"]["next"] = nx if any(nx.get(k) for k in ("name", "account", "pick", "variant", "saved_model")) else None
        out["live"]["deployment"] = deployed
        out["live"]["start_problem"] = self.start_problem()
        out["live"]["costs_said"] = fill_sim.assumed(self.root)   # every question before Live says it
        return out

    def live_choices(self) -> Dict[str, Any]:
        return {"paper_exits": paper_exits(self.root), "paper_accounts": paper_accounts(self.root),
                "picks": live_picks(self.root)}

    def status(self) -> Dict[str, Dict[str, Any]]:
        out = self.control_status()
        out["live"].update(self.live_choices())
        return out

    def _refused(self, names=(), file=None, run=None) -> Optional[str]:
        """Why these Demo accounts, this model file, or this whole saved model (run) may not go on Live. The same rules the page shows."""
        from dashboard.data import live_refusals, round_refusal
        from tools import live_models

        try:
            why = live_refusals(self.root)
        except (OSError, ValueError, KeyError, TypeError):
            return "Demo's board could not be read, so the account's state is unknown. Try again in a minute."
        if run is not None:
            return round_refusal(self.root, why, run)
        return next((f"{name}: {why[name]}" for name in names if why.get(name)), None) or (live_models.rejected(self.root, file) if file else None)

    def _next_path(self) -> Path:
        return self._last_start("live").with_name("live_next.json")

    def _live_model_profile(self):
        from config import apply_env, load_settings
        from tools import live_models

        return live_models.profile(apply_env(load_settings(self.root / "settings.json"), "live"))

    def _catalog(self, profile, variants=None, **only):
        """The saved models. What the server refuses has its reason here instead of Go Live; a Compass model says how it did in Demo."""
        from tools import live_copy, live_models

        rows = live_models.catalog(self.root, profile, **only)
        if any(row.get("kind") == "compass" and not row.get("engine") for row in rows):
            demo = {v["whole_model"]: v["evidence"] for v in variants or live_copy.variants(self.root)["variants"] if v.get("whole_model")}
        for row in rows:
            if row.get("kind") == "compass" and not row.get("reason"):
                if why := self._refused(run=row):
                    row["reason"] = why
                elif not row.get("engine") and (said := demo.get(row["id"], {})).get("warning"):
                    row["warning"] = " ".join(filter(None, (row.get("warning"), said["reason"])))
        return rows

    def live_ways(self) -> List[Dict[str, Any]]:
        """List selectable Live variants that use a selector or every strategy the model judges."""
        from config import ConfigError
        from tools import live_copy

        variants, out = refuse_for_live(self.root, live_copy.variants(self.root))["variants"], []
        books = live_copy.accounts(self.root / "logs" / "paper_lab")
        for row in variants:
            a = books.get(row["label"]) or {}
            if not (a.get("selector_model") or a.get("strategies")):
                continue
            pick = bool(a.get("selector_model"))
            out.append({"way": "selector" if pick else "all", "name": row["label"], "account": row["label"], "model": None,
                        "strategies": ((a.get("selector_policy") or {}).get("strategies") if pick else a["strategies"]) or [],
                        "exits": "the selector picks one for every trade" if pick else f"automatic ({a.get('exit_variant')}) for every strategy, fixed at the entry",
                        "coins": live_copy.coins(self.root), "leverage": a.get("lev"),
                        "warning": row["evidence"]["reason"] if row["evidence"].get("warning") else None,
                        "off": None if row["admission"]["allowed"] else row["admission"]["reason"]})
        try:
            profile = self._live_model_profile()
        except (ConfigError, OSError, ValueError, TypeError, KeyError):
            profile = None
        for row in self._catalog(profile, variants, rounds_only=True):
            if not row.get("publication"):
                continue   # a round that did not finish: no model yet
            strategies = row["lines"] if "lines" in row else row.get("strategies") or []
            exits = "each line has its own" if "lines" in row else "the model picks one for every trade" + (f": {', '.join(row['exits'])}" if row.get("exits") else "")
            if row.get("engine"):
                # The full winners list belongs in the model's card.
                count = len(strategies)
                strategies = [f"{count} approved line{'s' if count != 1 else ''}"] if "lines" in row else []
                exits = "See Training > Saved models"
            out.append({"way": "selector", "name": row["label"], "account": None, "model": row["id"],
                        "strategies": strategies, "exits": exits,
                        "coins": None, "leverage": (row.get("manual_profile") or {}).get("leverage"),
                        "warning": (row.get("summary") or {}).get("short") if row.get("engine") else row.get("warning"),
                        "off": row.get("reason")})
        names = self._shown_names()
        return [{**row, "shown": names.get(row["name"], (row["name"], ""))[0]} for row in out]

    def _shown_names(self) -> Dict[str, Tuple[str, str]]:
        """What the pages show for each account in Demo (data.shown_names)."""
        from dashboard import data

        return data.shown_names(self.root, _read_json(self.root / "logs" / "paper_lab" / "board.json").get("accounts") or [], time.time() * 1000)

    def ask_all(self) -> Tuple[int, str]:
        """Request a separate Demo account for all strategies supported by the model."""
        from engine.demo import places
        from tools import live_copy

        if any(a.get("strategies") for a in live_copy.accounts(self.root / "logs" / "paper_lab").values()):
            return 409, "Demo has that account already."
        if places.champion(self.root) is None:
            return 409, "There is no champion model now, so Demo can not make that account."
        places.ask(self.root)
        return 200, "Asked. Demo makes the account within about five minutes. Then press Put on Live here."

    def saved_models(self):
        from config import ConfigError
        from tools import live_copy, live_models

        saved = live_copy.saved_choice(self.root, strict=True)
        receipt = live_copy.running_choice(self.root)
        try:
            pid = int(runlock.pid_path("live", self.root).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pid = None
        try:
            profile = self._live_model_profile()
        except (ConfigError, OSError, ValueError, TypeError, KeyError):
            profile = None
        running = bool(pid is not None and receipt.get("pid") == pid and _held(runlock.lock_path("live", self.root)))
        previous = saved.get("previous_choice")
        selected = saved.get("saved_model")
        models = self._catalog(profile)
        prior = previous.get("saved_model") if isinstance(previous, dict) else None
        if prior and prior.get("engine"):
            prior_row = next((row for row in models if row["id"] == prior["model"] and not row.get("reason")
                              and row.get("version") == prior["version"] and row.get("manual_profile") == prior["manual_profile"]), {})
            prior_summary = {"previous_summary": prior_row.get("summary")}
        else:
            prior_summary = {}
        from engine.demo import fill_sim

        names = self._shown_names()
        for row in models:
            if row.get("label") in names:
                row["shown"], row["shown_small"] = names[row["label"]]
        return {"models": models, "shown": {name: shown for name, (shown, _) in names.items()}, "revision": live_copy.choice_revision(saved),
                "selected": selected, "next_name": saved.get("name"), "active": receipt.get("pick") if running else None,
                "applied": bool(running and receipt.get("applied_revision") == live_copy.choice_revision(saved)),
                "rollback": (previous.get("name") or "Clear the selection for next Start")
                if isinstance(previous, dict) else None,
                "previous": prior, "costs_said": fill_sim.assumed(self.root), **prior_summary}

    def save_live_model(self, body):
        from config import ConfigError
        from tools import live_copy, live_models

        if body.get("confirm") != "LIVE":
            return 400, "Type LIVE to confirm the saved model selection."
        expected = body.get("revision")
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{32}|[a-f0-9]{64}", expected):
            return 400, "Refresh Saved models and review the current selection."
        action = body.get("model_action")
        try:
            saved = live_copy.saved_choice(self.root, strict=True)
            if expected != live_copy.choice_revision(saved):
                return 409, "The saved Live selection changed. Refresh and review it again."
            if action == "select" and isinstance(body.get("id"), str):
                run = live_models.resolve(self.root, body["id"], self._live_model_profile())
                if run["version"] != body.get("version") or run["manual_profile"]["fingerprint"] != body.get("profile"):
                    return 409, "The saved model or Live configuration changed. Review it again."
                if why := self._refused(run=run):
                    return 409, f"Not set. {why} Nothing changes for a Live that runs now."
                if run == saved.get("saved_model") and not approve_again(saved):
                    return 409, "This exact model is already selected for Live."
                choice = {"name": run["model"], "saved_model": run, "set_ms": int(time.time() * 1000)}
            elif action == "rollback" and isinstance(saved.get("previous_choice"), dict):
                choice = saved["previous_choice"]
                if not choice.get("saved_model") and choice and (why := self._refused([choice.get("name")])):
                    return 409, f"Not restored. {why}"
                if target := choice.get("saved_model"):
                    if live_models.resolve(self.root, target["model"], self._live_model_profile(), target.get("month")) != target:
                        return 409, "The previous model or Live configuration changed. Review it in Saved models."
                    if why := self._refused(run=target):
                        return 409, f"Not restored. {why}"
                elif variant := choice.get("variant"):
                    reference = live_copy._saved_reference(choice)
                    if reference:
                        exact = live_copy.approved_protection(self.root, reference)
                        why = "The previous exact Demo approval could not be verified."
                    else:
                        exact, why = exact_live_variant(self.root, variant)
                    if exact is None:
                        return 409, why
                if choice:
                    choice = {**choice, "set_ms": int(time.time() * 1000)}
            else:
                return 400, "Choose a saved model or a previous selection to restore."
            live_copy.save_choice(self.root, choice, expected=expected, action=action)
        except ConfigError as error:
            return 409, str(error)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return 409, "The Live selection could not be verified and saved. Refresh and review it again."
        return 200, "Live selection saved for the next confirmed start."

    def put_on_live(self, account: Any, confirm: Any, variant: Any = None) -> Tuple[int, str]:
        """Save the selected account for the next confirmed Live start, which uses its leverage."""
        if confirm != "LIVE":
            return 400, "Not set: you did not type LIVE."
        if variant is not None and account is not None:
            return 400, "Choose one exact Demo variant."
        name = str(account or "")
        if variant is not None:
            exact, why = exact_live_variant(self.root, variant)
            if exact is None:
                return 409, why
            name = exact["name"]
        st = self.status()["live"]
        acct = exact if variant is not None else next((p for p in st["paper_accounts"] if p["name"] == name), None)
        if acct:
            choice, lev, exit_rule = {"account": name}, acct["leverage"], acct["exit_rule"]
            if variant is not None:
                choice["variant"] = {key: variant[key] for key in ("id", "fingerprint")}
                if acct.get("bundle_account"):
                    choice["bundle_account"] = acct["bundle_account"]
            elif acct.get("account_pin"):
                choice["account_pin"] = acct["account_pin"]
        else:
            m, r = next(((m, r) for m in st["picks"]["models"] if m.get("available")
                         for r in m["strategies"] if r["account"] == name), (None, None))
            if m is None and name.startswith("three-level "):
                return 400, (f"{name} cannot run on Live: Live has no strategy selector, adaptive exit or self-adjusting "
                             "margin, so it cannot copy a three-level model or its control. It stays in Demo.")
            if m is None:
                return 400, f"Not set: {name} cannot run on Live: {why_not_live(self.root, name)}."
            choice = {"pick": {"model": m["id"], "strategies": [r["strategy"]]}}
            if "version" in m:
                choice["model_version"] = m["version"]
            lev, exit_rule = r["leverage"], r["exit_rule"]
        if why := self._refused([name], None if acct else m.get("file")):
            return 409, f"Not set. {why} Nothing changes for a Live that runs now."
        now_lev = (st["last"] or {}).get("leverage")
        try:
            from tools import live_copy

            live_copy.save_choice(self.root, {**choice, "name": name, "exit_rule": exit_rule, "leverage": lev,
                                             "set_ms": int(time.time() * 1000)})
        except (OSError, ValueError) as e:
            return 500, f"Not set: the choice could not be saved ({e})."
        if variant is not None:
            return 200, f"{name} is saved for the next Live Start. Its exact configuration will be checked again at Start."
        return 200, (f"{name} is set for Live (exit {exit_rule}" + (" and the first opposite signal" if acct and acct["opposite"]
                     else "") + f", leverage {now_lev or '?'}x -> {lev}x). Live keeps running as it is: restart Live "
                     "yourself (Stop, then Start Live and type LIVE) to apply it.")

    def _last_start(self, env: str) -> Path:
        """Leverage and exit rule of the last Start from this dashboard: what a running bot uses, and the
        dashboard's first choice after a reload."""
        return runlock.lock_path(env, self.root).with_name(f"{env}_last_start.json")

    def prepare_manual_start(self, revision):
        code, result = self.start_confirmation(revision)
        return code, result["message"], result["manual_start_id"]

    def start_confirmation(self, revision):
        from config import ConfigError
        from tools import live_copy, live_models

        def reply(code, message, ident=None, review=None):
            result = {"ok": code == 200, "message": message, "manual_start_id": ident}
            if review is not None:
                result["summary"] = review
            return code, result

        if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{32}|[a-f0-9]{64}", revision):
            return reply(400, "Review the saved Live model before Start.")
        try:
            saved = live_copy.saved_choice(self.root, strict=True)
            pick = saved.get("saved_model")
            if revision != live_copy.choice_revision(saved) or not pick:
                return reply(409, "The saved Live model selection changed. Review it before Start.")
            review = (live_models.engine_review(self.root, pick, self._live_model_profile(), int(time.time() * 1000),
                                                demo_said=live_models.engine_demo_said(self.root).get(pick["model"], ""))
                      if pick.get("engine") else None)
            return reply(200, "", live_copy.prepare_manual_start(self.root, revision), review)
        except ConfigError as error:
            return reply(409, str(error))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return reply(409, "The Live Start confirmation could not be prepared.")

    def start(self, env: Any, confirm: Any = None, leverage: Any = None, exit_rule: Any = None,
              strategy: Any = None, entry: Any = None, account: Any = None, pick: Any = None, variant: Any = None,
              saved_model_revision: Any = None, manual_start_id: Any = None) -> Tuple[int, str]:
        """strategy: the run's one strategy, or None: analyst.strategies as settings.json has it.
        entry (, Live): market, or a post-only limit at the best bid/ask cancelled after 1 (limit1) or 5 minutes.
        account (, Live): a paper account's name (paper_accounts): its strategy, exit rule, leverage and entry
        replace the four choices, and Live enters only its coins. None: as before, every scanned coin.
        Live takes only an account; a strategy, exit rule, leverage or entry of its own is refused.
        pick (, Live, instead of an account): {model: a live_picks id, strategies: [...]}: that model judges those
        strategies' signals as their Demo accounts do; leverage and exit come from those accounts (market entry,
        Live's six coins). Checked against what Demo runs now; the bot checks it again (bot.check_pick)."""
        from config import ConfigError, EXIT_RULES, LEVERAGES, STRATEGY_CHOICES
        from executor import ENTRY_CHOICES
        from tools import live_copy
        if env not in ENVS:
            return 400, "unknown environment"
        if env == "demo" and first_start.no_model(self.root):
            return 409, "No model yet, run a training first. Each finished training makes a Demo account."
        manual = saved_model_revision is not None
        if manual_start_id is not None and not manual:
            return 400, "Review the saved Live model before Start."
        run = None
        if manual:
            from tools import live_models

            if env != "live" or confirm != "LIVE" or any(x is not None for x in (
                    leverage, exit_rule, strategy, entry, account, pick, variant)):
                return 400, "Confirm Live Start with one saved model and the configured Live settings."
            if not isinstance(manual_start_id, str) or not re.fullmatch(r"[a-f0-9]{32}", manual_start_id):
                return 400, "Open a fresh Start Live prompt and type LIVE to confirm."
        try:
            saved = live_copy.saved_choice(self.root, strict=manual) if env == "live" else {}
            revision = live_copy.choice_revision(saved) if env == "live" else None
        except (OSError, ValueError, RecursionError):
            if not manual:
                raise
            return 409, "The saved Live model selection could not be read."
        if manual:
            run = saved.get("saved_model")
            if saved_model_revision != revision or not run:
                return 409, "The saved Live model selection changed. Review it before Start."
            if approve_again(saved):
                return 409, APPROVE_AGAIN
            try:
                profile = self._live_model_profile()
                if live_models.resolve(self.root, run["model"], profile, run.get("month")) != run:
                    return 409, "The saved model or Live configuration changed. Review it before Start."
                last = _read_json(self._last_start("live"))
                if last.get("leverage") is not None and any(
                        last.get(k, default) != profile[k]
                        for k, default in (("leverage", None), ("exit_rule", None), ("entry", "market"), ("opposite", False))):
                    return 409, "The configured Live leverage, entry or exits differ from the last Live Start. Review the existing Live configuration before switching models."
            except ConfigError as error:
                return 409, str(error)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                return 409, "The saved model or Live configuration could not be verified."
        if variant is not None:
            if env != "live" or account is not None or pick is not None or confirm != "LIVE":
                return 400, "Choose one exact Demo variant and confirm the existing Live Start."
            exact, why = exact_live_variant(self.root, variant, start=True)
            if exact is None:
                return 409, why
            account = exact["name"]
        coins: List[str] = []
        opposite = False   # Demo's opposite account: Live also closes at the first opposite signal
        picked = None
        if manual:
            leverage, exit_rule, entry = profile["leverage"], profile["exit_rule"], profile["entry"]
        elif env == "live":
            if any(x is not None for x in (leverage, exit_rule, strategy, entry)):
                return 400, ("Live takes no strategy, exit rule, leverage or entry of its own: choose one of the paper "
                             "accounts running in Demo.")
            if (account is None) == (pick is None):
                return 400, ("Choose one: a paper account running in Demo with closed trades, or a model with the "
                             "strategies it judges.")
        else:   # Demo (the paper lab) ignores them, but a wrong one is still refused
            leverage, exit_rule, entry = (3 if leverage is None else leverage, "vast" if exit_rule is None else exit_rule,
                                          "market" if entry is None else entry)
        if account is not None:
            picked = exact if variant is not None else (
                next((p for p in paper_accounts(self.root) if p["name"] == account), None) if env == "live" else None)
            if picked is None:
                return 400, "Choose one of the paper accounts Live can copy."
            if variant is None and saved.get("account") == account and saved.get("account_pin") not in (None, picked.get("account_pin")):
                return 409, "The saved Demo account changed. Verify it and use Put on Live again."
            strategy, exit_rule, leverage, entry, coins = (picked[k] for k in ("strategy", "exit_rule", "leverage", "entry",
                                                                                 "coins"))
            if variant is None and strategy not in STRATEGY_CHOICES:
                strategy = None   # the copy decides; Live's scan idles
            opposite = picked["opposite"]
            if not coins:
                return 400, f"The paper account {account} has no coin list yet."
        if pick is not None:
            if env != "live" or not isinstance(pick, dict):
                return 400, "A model pick is for Live only."
            got = live_picks(self.root)
            m = next((x for x in got["models"] if x["id"] == pick.get("model") and x.get("available")), None)
            if m is None:
                return 400, "Choose a model Demo runs now."
            rows, want = {r["strategy"]: r for r in m["strategies"]}, pick.get("strategies")
            if saved.get("pick") == {"model": m["id"], "strategies": want} and (
                    "model_version" in saved and saved["model_version"] != m["version"]):
                return 409, "The saved model version changed. Verify it and use Put on Live again."
            if not isinstance(want, list) or not want or len(set(map(str, want))) != len(want) \
                    or any(w not in rows for w in want):
                return 400, f"Tick one or more strategies that {m['label']} judges in Demo: " + ", ".join(rows) + "."
            if len({(rows[w]["leverage"], rows[w]["exit_rule"]) for w in want}) != 1:
                return 400, "These strategies run with different leverage or exits in Demo: start with one of them."
            leverage, exit_rule, entry, coins = rows[want[0]]["leverage"], rows[want[0]]["exit_rule"], "market", got["coins"]
            if not coins:
                return 400, "Demo has no coin list yet."
            run = {"model": m["id"], "label": m["label"], "file": m["file"], "kind": m["kind"], "champion": m["champion"],
                   "version": m["version"], "proven": m["proven"], "strategies": list(want),
                   "accounts": [rows[w]["account"] for w in want]}
        if not manual and (not isinstance(leverage, int) or leverage not in LEVERAGES):
            return 400, "Choose leverage 3x, 5x or 10x."
        if not isinstance(exit_rule, str) or exit_rule not in EXIT_RULES:
            return 400, "Choose an exit rule: " + ", ".join(EXIT_RULES) + "."
        if variant is None and strategy is not None and strategy not in STRATEGY_CHOICES:
            return 400, "Choose a strategy: " + ", ".join(STRATEGY_CHOICES) + "."
        if entry not in ENTRY_CHOICES:
            return 400, "Choose an entry: " + ", ".join(ENTRY_CHOICES) + "."
        name = "Demo" if env == "demo" else "Live"
        st = (self.control_status() if manual else self.status())[env]
        if st["running"]:
            return 409, f"The {name} bot is already running."
        if env != "demo" and not st["keys"]:
            return 400, f"The {name} key is missing in settings.json (section okx_live)."
        if env == "live" and confirm != "LIVE":
            return 400, "Live only starts when you type LIVE."
        if manual and (why := self._refused(run=run)):
            return 409, f"Live not started. {why}"
        if env == "live" and not manual and (why := self._refused([account] if account is not None else run["accounts"], run and run.get("file"))):
            return 409, f"Live not started. {why}"
        args =([sys.executable, "-u", str(self.root / "bot.py"), f"--{env}"]
                + ([] if manual else ["--leverage", str(leverage), "--exit-rule", exit_rule])
                + (["--strategy", strategy] if strategy else [])
                + (["--confirm-live"] if env == "live" else [])
                + (["--entry", entry] if env == "live" and not manual and entry != "market" else [])
                + (["--coins", ",".join(coins)] if coins else [])   # entries only on the account's coins
                + (["--opposite"] if opposite else [])
                + (["--account", account] if account is not None else [])   # Live trades the account as it is
                + (["--copy-variant-id", variant["id"], "--copy-fingerprint", variant["fingerprint"]] if variant is not None else [])
                + (["--copy-account-pin", picked["account_pin"]] if picked and picked.get("account_pin") else [])
                + (["--live-revision", revision] if revision else [])
                + (["--pick", json.dumps(run)] if run else []))   # the operator's model and strategies
        if env == "demo":   # Demo is the paper lab: live prices, pretend money, no key, no orders, no OKX Demo
            args = [sys.executable, "-u", str(self.root / "tools" / "paper_lab.py")]
        else:
            try:
                request = live_copy.register_launch(self.root, revision, args[3:], manual_start_id=manual_start_id)
            except (OSError, ConfigError, ValueError, RecursionError) as error:
                return 409, f"Live Start could not be confirmed: {error}"
            args += ["--live-intent", request]
        try:
            self._launch(env, args)
        except OSError:
            if not manual:
                raise
            return 409, "Live Start could not be completed. Check Live status before confirming a fresh Start."
        if env == "demo":
            return 200, "Paper lab started in the background: every strategy on live prices with pretend money, no orders."
        try:
            p = self._last_start(env)
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(p, json.dumps({"leverage": leverage, "exit_rule": exit_rule, "strategy": strategy, "entry": entry,
                                     "account": account, "pick": run, "opposite": profile["opposite"] if manual else opposite,
                                     **({"variant": {key: variant[key] for key in ("id", "fingerprint")}} if variant is not None else {})}))
        except OSError:
            pass   # only the dropdowns' memory: the bot has already started
        if variant is not None:
            return 200, f"Live Start requested for {account}. Startup verifies the exact configuration before processing."
        if manual:
            return 200, f"Live Start requested for {run['model']}. Startup verifies the exact model and Live configuration."
        if run:
            return 200, (f"Live bot started with {run['label']}" + ("" if not run["file"] or run["proven"] else " (unproven)")
                         + f" judging {', '.join(run['strategies'])}, exit rule {exit_rule}, {leverage}x leverage, "
                         f"entries {ENTRY_NAMES[entry]}, only {', '.join(coins)}; Live's automatic follow of a Demo "
                         "account is off for this run. In the background (no window).")
        return 200, (f"{name} bot started: {strategy or (picked or {}).get('strategy') or 'strategies as in settings.json'}, "
                     f"exit rule {exit_rule}, "
                     f"{leverage}x leverage, entries {ENTRY_NAMES[entry]}"
                     + (f", as the paper account {account}: only {', '.join(coins)}" if coins else "")
                     + (", also closing at the first opposite signal" if opposite else "")
                     + ", in the background (no window).")

    def start_collector(self) -> Tuple[int, str]:
        """tools/collect_liquidations.py in the background, one at a time (it holds its own lock as well)."""
        if runlock.is_locked(runlock.lock_path(COLLECTOR, self.root)):
            return 409, "The liquidation collector is already running."
        self._launch(COLLECTOR, [sys.executable, "-u", str(self.root / "tools" / "collect_liquidations.py")])
        return 200, "Liquidation collector started in the background (no window)."

    def autostart(self) -> Optional[str]:
        """when the dashboard starts, the liquidation collector too, unless it already runs."""
        return None if runlock.is_locked(runlock.lock_path(COLLECTOR, self.root)) else self.start_collector()[1]

    def _launch(self, env: str, args: List[str]) -> None:
        """Starts a program without a window (item 6); what it prints goes to logs/<env>_console.log, whose end the
        page shows."""
        stop = runlock.stop_request_path(env, self.root)
        if stop.exists():
            stop.unlink()
        log = console_log(env, self.root)
        log.parent.mkdir(parents=True, exist_ok=True)
        if log.exists() and log.stat().st_size > CONSOLE_MAX:
            log.replace(log.with_name(f"{env}_console_old.log"))
        kw: Dict[str, Any] = {"cwd": str(self.root), "stdin": subprocess.DEVNULL,
                              "env": {**os.environ, "PYTHONIOENCODING": "utf-8"}}
        if os.name == "nt":   # no window to close by hand; closing the dashboard leaves it running
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        with open(log, "ab") as out:   # the program keeps its own copy of the handle
            out.write(f"\n==== started from the dashboard {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n".encode())
            out.flush()
            self.popen(args, stdout=out, stderr=subprocess.STDOUT, **kw)
        self._note(env, started_ms=int(time.time() * 1000), stop_ms=None)

    def _note(self, env: str, **what: Any) -> None:
        """When this dashboard started and stopped it: a bot that ends without a Stop shows red on the page."""
        try:
            p = run_file(env, self.root)
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(p, json.dumps({**_read_json(p), **what}))
        except OSError:
            pass   # only the page's red line depends on it

    def stop(self, env: Any) -> Tuple[int, str]:
        if env not in (*ENVS, COLLECTOR):
            return 400, "unknown environment"
        name = {"demo": "Demo bot", "live": "Live bot"}.get(env, "liquidation collector")
        self._note(env, stop_ms=int(time.time() * 1000))   # also for one that already ended: its red line goes
        if not runlock.is_locked(runlock.lock_path(env, self.root)):
            return 200, f"The {name} was not running."
        asked = self._pid(env) if env != COLLECTOR else None
        p = runlock.stop_request_path(env, self.root)
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(p, "stop")
        if env == COLLECTOR:   # only the stop request, never ended hard
            return 200, "Stop request sent. The liquidation collector stops within seconds."
        if asked is not None:
            timer = threading.Timer(self.kill_after_s, self._force_stop, args=(env, asked))
            timer.daemon = True
            timer.start()
        if env == "demo":
            return 200, "Stop request sent. The paper lab stops within seconds; its books are saved."
        return 200, f"Stop request sent. The {name} bot stops after the current round; stops on OKX stay in place."

    def _pid(self, env: str) -> int | None:
        try:
            pid = int(runlock.pid_path(env, self.root).read_text(encoding="utf-8").strip())
            return pid if pid > 0 else None
        except (OSError, ValueError):
            return None

    def _force_stop(self, env: str, asked: int) -> None:
        """Only the bot that was asked to stop can be ended by this timer."""
        if asked <= 0 or self._pid(env) != asked or not runlock.is_locked(runlock.lock_path(env, self.root)):
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(asked), "/T", "/F"], capture_output=True)
            else:
                os.kill(asked, signal.SIGKILL)
        except OSError:
            pass


SKIP_MOST, SKIP_S = 1_000_000, 1.0   # a refused request: the most text read and dropped, and the most time for it

PIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PIN</title>
<style>body{margin:12vh auto;max-width:22rem;padding:0 1rem;font:16px/1.5 "Segoe UI",system-ui,sans-serif;background:#0d0f12;color:#e8eaed}h1{font-size:20px}
input,button{font:inherit;padding:.5rem .7rem;border-radius:6px;border:1px solid #5f6670;background:#181b20;color:inherit}input{width:11rem}small{color:#a9afb8}</style></head>
<body><h1>Enter the PIN</h1><p role="status"><!--said--></p><form method="post" action="/unlock"><input name="pin" type="password" inputmode="numeric" autocomplete="off" maxlength="32"
aria-label="PIN" required autofocus> <button>Open</button></form><p><small>It is set on the PC itself: Settings, Changes from other devices. This connection is not encrypted:
someone on your home network who can listen in could still read the PIN.</small></p></body></html>"""
OTHER_COPY = "Another copy of the engine has this address now, so nothing was done. Open the right one with the Start file in its own folder."


class Handler(BaseHTTPRequestHandler):
    root: Path = ROOT
    demo_root: Path | None = None
    env: str = "demo"
    phone: bool = False
    settings_token: str = ""
    token: str = ""
    control: Optional[BotControl] = None
    server_version = "OKXDeskDashboard/2.0"
    _unread = True   # do_POST has not read this request's text

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _accepts_gzip(self) -> bool:
        encodings = ",".join(self.headers.get_all("Accept-Encoding", []))
        for item in encodings.split(","):
            coding, separator, weight = item.partition(";")
            if coding.strip().lower() != "gzip":
                continue
            if not separator:
                return True
            name, _, quality = weight.partition("=")
            if name.strip().lower() == "q":
                try:
                    if 0 < float(quality) <= 1:
                        return True
                except ValueError:
                    pass
        return False

    def _skip_text(self) -> None:
        """Read and drop the text of a refused request: Windows breaks a connection that closes with text unread (10053), before the asker has read
        the refusal. At most SKIP_MOST bytes and SKIP_S seconds in all, so nobody keeps this thread busy."""
        self._unread = False
        try:
            left, seconds = int(self.headers.get("Content-Length") or 0), SKIP_S
        except ValueError:
            left = -1
        if left < 0:   # no usable length: only what is already on its way
            left, seconds = SKIP_MOST, SKIP_S / 5
        left, until = min(left, SKIP_MOST), time.monotonic() + seconds
        try:
            while left > 0 and (wait := until - time.monotonic()) > 0:
                self.connection.settimeout(wait)
                got = len(self.rfile.read1(min(left, 65536)))
                if not got:
                    break
                left -= got
        except OSError:   # too slow, or gone: the refusal goes out as before
            pass
        self.connection.settimeout(None)

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store", *,
              headers: Optional[Dict[str, str]] = None, zipped: Optional[bytes] = None) -> None:
        if self.command == "POST" and self._unread:
            self._skip_text()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if self.command == "GET" and (ctype == "application/json" or ctype.startswith(("text/html", "text/javascript"))):
            self.send_header("Vary", "Accept-Encoding, X-Desk-Revision" if headers else "Accept-Encoding")
            if len(body) >= 1024 and self._accepts_gzip():
                body = zipped if zipped is not None else gzip.compress(body, compresslevel=1, mtime=0)
                self.send_header("Content-Encoding", "gzip")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass   # a hidden tab or a closed browser cancelled the read

    def _json(self, code: int, obj: Any, *, feed: str = "") -> None:
        if self.command == "POST" and code in (200, 202):
            self.server.invalidate_reports()
        prepared = obj if isinstance(obj, _PreparedJson) else None
        base = self.headers.get("X-Desk-Revision")
        if not feed or not base or code != 200 or (prepared.error if prepared else obj.get("error")):
            if prepared:
                self._send(code, prepared.body, "application/json", zipped=prepared.zipped)
            else:
                self._send(code, dumps(obj), "application/json")
            return
        fields, marks, revision = (prepared.fields, prepared.marks, prepared.revision) if prepared else _report_fields(obj)
        # Store fingerprints only. A tab that fell behind, switched feed, or reconnected gets a full snapshot.
        with self.server.feed_lock:
            history = self.server.feed_revisions
            previous = history.get((feed, base))
            history[feed, revision] = marks
            history.move_to_end((feed, revision))
            if len(history) > 24:
                history.popitem(last=False)
        headers = {"X-Desk-Revision": revision, **({"X-Desk-Older": str(prepared.older)} if prepared and prepared.older else {})}
        zipped = None
        if previous is not None:
            changed = b",".join(key + b":" + value for key, value in fields.items() if marks[key] != previous.get(key))
            removed = b",".join(key for key in previous if key not in fields)
            body = b'{"changed":{' + changed + b'},"removed":[' + removed + b']}'
            headers["X-Desk-Delta"] = base
        else:
            body = prepared.body if prepared else _report_body(fields)
            zipped = prepared.zipped if prepared else None
        self._send(code, body, "application/json", headers=headers, zipped=zipped)

    def _poll_json(self, feed, build, *args):
        if self.headers.get("X-Desk-Revision"):
            report = self.server.prepare(feed, _PreparedJson, build, *args, first=feed.startswith("graph/") and self.headers["X-Desk-Revision"] == "full")
            if report is None:
                return self._json(202, {"preparing": True})
            return self._json(200, report, feed=feed)
        return self._json(200, build(*args))

    def _visitor(self) -> str:
        return self.client_address[0]

    def _local(self) -> bool:   # the laptop itself: only there the token and the Start/Stop buttons are given out
        return self._visitor() in ("127.0.0.1", "::1")

    def _host_ok(self) -> bool:
        host, _, port = self.headers.get("Host", "").rpartition(":")
        if port != str(self.server.server_address[1]):
            return False
        own = host in ("127.0.0.1", "localhost")   # the laptop's own names say nothing about who asks: look at the peer too
        if own and self._local():
            return True
        try:   # phone view: asked by bare address (a website pointing its own name here is refused), never from the internet, and only while there is a PIN
            return (self.phone and self.server.pin.status()["set"] and (own or bool(ipaddress.ip_address(host)))
                    and not ipaddress.ip_address(self._visitor()).is_global)
        except ValueError:
            return False

    def _other_copy(self) -> bool:
        """The icon and the start file say whose dashboard they want."""
        asked = self.headers.get("X-Desk-Copy") or (parse_qs(self.path.partition("?")[2]).get("copy") or [None])[0]
        return asked is not None and asked != first_start.copy_id(self.root)

    def _known(self) -> bool:
        """This PC, or a device that gave the PIN less than 15 minutes ago: the page's own header or the browser's cookie says so."""
        cookie = re.search(r"(?:^|; )desk_session=([\w-]+)", self.headers.get("Cookie") or "")
        return self._local() or any(self.server.pin.allowed(x, self._visitor()) for x in (self.headers.get("X-Desk-Session"), cookie and cookie[1]))

    def _pin_page(self, code: int, said: str = "") -> None:
        self._send(code, PIN_PAGE.replace("<!--said-->", said).encode("utf-8"), "text/html; charset=utf-8")

    def _unlock(self) -> None:
        """The form of the PIN page: all that another device can send before it has given the PIN."""
        size = self.headers.get("Content-Length") or ""
        if (self._local() or not self._host_ok() or self.headers.get("Origin") != f"http://{self.headers.get('Host', '')}"
                or not re.fullmatch(r"[0-9]{1,3}", size)):
            return self._send(403, b"refused", "text/plain")
        self._unread = False
        self.connection.settimeout(5)   # and one read, so a form that never comes holds this thread no longer
        pin = parse_qs(self.rfile.read1(int(size)).decode("ascii", "replace")).get("pin", [""])[0]
        try:
            session = self.server.pin.unlock(pin, self._visitor())
        except gear_store.Refused as refused:
            return self._pin_page(refused.code, str(refused))
        except OSError as error:
            return self._pin_page(503, f"The PIN could not be checked ({type(error).__name__}).")
        self._send(303, b"", "text/plain", headers={"Location": "/", "Set-Cookie": self._cookie(session)})

    @staticmethod
    def _cookie(session: str) -> str:
        return f"desk_session={session}; Path=/; Max-Age={gear_pin.SESSION_S}; HttpOnly; SameSite=Strict"

    def _settings_token(self) -> str:
        """The token POST /api/settings asks of this visitor, or "". The laptop uses the page's own token; a device --phone
        lets in gets one that no other route accepts, and needs a PIN session as well."""
        if self.control is None or not self._host_ok():
            return ""
        return self.token if self._local() else self.settings_token if self.phone else ""

    def _settings_get(self, q: str):
        card = (parse_qs(q).get("card") or [None])[0]
        token, why = self._settings_token(), "View only: this dashboard was started without controls."
        pin = self.server.pin.status()
        if token and not self._local() and not pin["set"]:
            token, why = "", gear_pin.NO_PIN
        body = {**gear_store.for_browser(self.root), "about": gear_store.ABOUT.get(card), "rows": gear_store.view(self.root, card, local=self._local()),
                "local": self._local(), "token": token, "why": None if token else why, "pin": pin if self._local() else {"set": pin["set"]}}
        if card == "market_data":
            body["data_input"] = self.server.data_input.view()
        if card is None:
            body["audit"] = gear_store.audit(self.root)
        return self._json(200, body)

    def _strategies(self, q: str = "", body: Any = None, who: str = ""):
        """The Strategy Manager's view, one export, or (with a body, behind the settings gates) one change."""
        try:
            from dashboard import strategy_manager
        except (OSError, ValueError, ImportError) as e:
            return self._json(503, {"ok": False, "message": f"The strategies could not be read ({type(e).__name__})."})
        try:
            if body is not None:
                said = strategy_manager.change(self.root, body, who=who, local=self._local())
                return self._json(200, {"ok": True, "message": said})
            if sid := (parse_qs(q).get("export") or [None])[0]:
                return self._json(200, strategy_manager.export(self.root, sid))
            lab = self.demo_root if self.demo_root is not None else self.root / "logs" / "paper_lab"
            return self._json(200, {**strategy_manager.view(self.root, lab), "local": self._local(), "can": bool(self._settings_token())})
        except gear_store.Refused as refused:
            return self._json(refused.code, {"ok": False, "message": str(refused)})
        except (OSError, ValueError, TypeError, KeyError) as e:
            return self._json(503, {"ok": False, "message": f"The strategies could not be {'saved' if body is not None else 'read'} ({type(e).__name__}). Look again before you repeat this."})

    def _settings_post(self, path: str, body: Any):
        who = "this PC" if self._local() else f"another device ({self._visitor()})"
        card, key = (body.get("card"), body.get("key")) if isinstance(body, dict) else (None, None)
        try:
            if path.endswith("/pin"):
                if not self._local():
                    return self._json(403, {"ok": False, "message": "The PIN is set, changed and removed only on the desk PC itself."})
                if not isinstance(body, dict) or body.keys() not in ({"pin"}, {"remove"}) or body.get("remove", True) is not True:
                    return self._json(400, {"ok": False, "message": "Invalid PIN request."})
                return self._json(200, {"ok": True, "message": self.server.pin.remove(who) if "remove" in body else self.server.pin.set(body["pin"], who)})
            if path.endswith("/unlock"):
                if self._local():
                    return self._json(400, {"ok": False, "message": "The desk PC needs no PIN."})
                session = self.server.pin.unlock(body.get("pin") if isinstance(body, dict) else None, self._visitor())
                return self._send(200, dumps({"ok": True, "message": "Changes are open for 15 minutes in this window.", "session": session}), "application/json",
                                  headers={"Set-Cookie": self._cookie(session)})
            if not self._known():
                known = self.server.pin.status()["set"]
                return self._json(403, {"ok": False, "need_pin": known, "message": "Enter the PIN to change something from this device." if known else gear_pin.NO_PIN})
            if path == PORTABLE:
                if not self._local():
                    raise gear_store.Refused("Portable settings are applied on this PC.", 403)
                from dashboard import settings_transfer
                result = settings_transfer.transfer(self.root, body, who)
                _training_memo.clear()
                dashboard_data._arch_memo.clear()
                return self._json(200, {"ok": True, **result})
            if path == STRATEGIES:   # after the PIN, as every other change
                return self._strategies(body=body, who=who)
            if card == "first_start" and path.endswith("/action"):
                return self._json(200, {"ok": True, "message": first_start.act(self.root, body, local=self._local())})
            if path.endswith("/action"):
                if card == "market_data" and isinstance(body.get("action"), str) and body["action"] in data_sources.ACTIONS:
                    return self._json(200, {"ok": True, "message": self.server.data_sources.act(body, who=who, local=self._local())})
                if card != "market_data" or body.get("action") not in ("load_files", "open_inbox"):
                    return self._json(400, {"ok": False, "message": "Unknown action."})
                if body["action"] == "load_files":
                    started = self.server.data_input.start("load", who)
                    return self._json(202 if started else 409, {"ok": started, "message": "Checking the inbox." if started else "The folders are being read. Try again in a moment."})
                if not self._local():
                    return self._json(403, {"ok": False, "message": "The folder opens only on the desk PC itself."})
                inbox = self.root / data_input.INBOX
                inbox.mkdir(parents=True, exist_ok=True)
                os.startfile(inbox)
                return self._json(200, {"ok": True, "message": "The inbox folder is open on this PC."})
            if not isinstance(body, dict) or body.keys() not in ({"card", "key", "value"}, {"card", "key", "reset"}, {"undo"}, {"undo", "card"}):
                return self._json(400, {"ok": False, "message": "Invalid settings request."})
            if body.get("undo") is True:
                message = gear_store.undo(self.root, card, who=who, local=self._local())
            elif body.get("reset") is True or body.get("value") is not None:
                message = gear_store.change(self.root, card, key, body.get("value"), who=who, local=self._local())
            else:
                return self._json(400, {"ok": False, "message": "Invalid settings request."})
        except gear_store.Refused as refused:
            return self._json(refused.code, {"ok": False, "message": str(refused)})
        except OSError as error:   # the kind of error only: never a value or a path
            return self._json(503, {"ok": False, "message": f"The dashboard could not save this ({type(error).__name__}). Look at the change log before you try again."})
        _training_memo.clear()
        dashboard_data._arch_memo.clear()
        return self._json(200, {"ok": True, "message": message})

    def _desk_status(self, root: Path, env: str, summary: bool, compact: bool = False) -> Dict[str, Any]:
        view = build_view(root, env=env, include_agents=False, **({"compact": True} if compact else {}))
        view["live_unprotected"] = dashboard_data.live_unprotected(self.root)
        if env == "demo":   # Demo is the paper lab; its board is in the folder its page is read from
            lab = _paper_lab(root if self.demo_root is not None else root / "logs" / "paper_lab", view["generated_ms"])
            view["paper_lab"] = lab
            if lab:
                view["positions"] = lab.pop("positions")
                try:   # paper_bar.numbers is kept per board; here and not in data.py, which is part of the workers' release
                    from tools import paper_bar
                    held = {x["name"]: x["survives"] for x in paper_bar.numbers(self.root)}
                    lab["accounts"] = [{**a, "survives": held.get(a.get("name"))} for a in lab["accounts"]]
                except Exception:  # noqa: BLE001  the accounts still show
                    pass
                view["positions_available"] = True
        # newest first, so the table's first row is what Position & protection shows unless one is picked
        view["positions"] = sorted(view.get("positions") or [], key=lambda p: -(p.get("opened_ms") or 0))
        if compact:
            view["positions"] = [{"stop_confirmed": p.get("stop_confirmed")} for p in view["positions"]]
            view["desk_summary"] = True
        if not summary:
            meta = view.get("meta") or {}
            log_dir = root / "logs"
            if meta.get("log_dir") != "logs":
                log_dir /= env
            view["architecture"] = _status_architecture(self.root, env, log_dir, meta.get("inst_id"))
        try:   # the training that started by itself: its banner, on both pages
            from tools.training_page import round_progress as saved_progress
            banner = auto_train.banner(self.root)
            if banner is not None:
                banner["progress"] = saved_progress(self.root, None if banner["kind"] == "running" else {})
                if banner["kind"] == "running":   # per stage and per PC, in percent
                    progress = banner["progress"]
                    if progress.get("compass_id"):
                        progress.update(round_progress.brief(round_progress.view(self.root, alive=_held(auto_train.lock_file(self.root)))))
                        if banner["id"].startswith("running-"):
                            banner["text"] = f"Training running · {progress['step']}"
                    else:
                        from dashboard_data import round_detail
                        progress["detail"] = round_detail(self.root)
            view["training"] = banner
        except Exception:  # noqa: BLE001
            view["training"] = None
        view["workers"] = workers_state(self.root)   # Pause / Resume workers
        view["exam_months"] = UNSEEN_MONTHS
        try:
            from dashboard import strategy_manager
            view["strategies"] = strategy_manager.count(self.root)
        except (OSError, ValueError):
            view["strategies"] = None
        try:   # item 6: Live, Demo and the training, which run without windows
            view["programs"] = programs(self.root)
        except Exception:  # noqa: BLE001
            view["programs"] = None
        try:   # the installed build and which part still runs older code
            from dashboard_data import version_view
            view["version"] = version_view(self.root, view.get("programs"), STARTED_MS)
        except Exception:  # noqa: BLE001
            view["version"] = None
        try:   # worker failures use the shared receipt scan, independent of the Training page
            view["warnings"] = (dashboard_warnings(self.root, training_farm(self.root), view["programs"])
                                if view["programs"] is not None else None)
        except Exception:  # noqa: BLE001
            view["warnings"] = None
        try:   # what only the operator can supply; Live's keys only as BotControl's own yes/no
            from dashboard_data import owner_needs
            if isinstance(self.control, BotControl):
                try:
                    keys, _, _ = self.control._has_keys("live")
                except Exception:  # noqa: BLE001  same owner-facing state as BotControl.status
                    keys = False
                controls = {"live": {"keys": keys}}
            else:
                controls = self.control.status() if self.control is not None else None
            view["needs"] = owner_needs(self.root, controls, view.get("programs"))
        except Exception:  # noqa: BLE001
            view["needs"] = None
        try:
            from dashboard_data import data_notices
            view["data_notices"] = data_notices(self.root)
        except Exception:  # noqa: BLE001
            view["data_notices"] = None
        try:   # paper accounts proved in paper, for the Ready for Live card (it only fills a form)
            view["ready"] = _status_ready(self.root, _stamp(self.root / "logs/paper_lab/board.json"),
                                              _stamp(self.root / "logs/training/bootstrap.json"))
        except Exception:  # noqa: BLE001
            view["ready"] = None   # not known, which is not the same as none
        view.pop("agents", None)
        view.pop("handoff_events", None)
        try:
            from dashboard.b407_deployment import deployment

            view["b406_deployment"] = deployment(self.root)
        except (OSError, ValueError, TypeError, KeyError):
            view["b406_deployment"] = None
        return view

    def _learning(self, status: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        learning = status.get("learning")
        if not learning:
            return learning
        reason = dashboard_data.live_reason(self.root, learning.get("reason"))
        return learning if reason == learning.get("reason") else {**learning, "reason": reason, "running": True}

    def _training_summary(self, control: bool) -> Dict[str, Any]:
        from tools.training_page import training_summary

        status = auto_train.scheduler.training_status(self.root, time.time(), control)
        summary = training_summary(self.root, training_farm(self.root), fresh_workers=True)
        if isinstance(summary.get("worker_farm"), dict):
            summary["worker_farm"] = with_worker_rows(self.root, summary["worker_farm"])
        return {**summary, "learning": self._learning(status)}

    def _training_controls(self, control: bool) -> Dict[str, Any]:
        status = auto_train.scheduler.training_status(self.root, time.time(), control)
        pause_observed_s = time.time()
        hold = auto_train.paused(self.root)
        resume = auto_train.resume_view(self.root) if hold else None
        if hold:
            hold = {**hold, "message": hold.get("why") or resume["message"]}
        force = status.get("force") or {}
        if force.get("state") == "idle" and not hold:
            why = ("A Training writer is active." if _held(auto_train.lock_file(self.root)) else
                   _force_checkpoint_block(self.root))
            if why:
                status = {**status, "force": {**force, "can_request": False, "message": why}}
        return {**status, "learning": self._learning(status), "paused": hold, "resume": resume,
                "pause_observed_s": pause_observed_s, "workers": workers_state(self.root)}

    def _training_replay_findings(self) -> Dict[str, Any]:
        from tools.training_page import training_replay_findings

        return training_replay_findings(self.root, training_built(self.root).get("round_process") or {})

    def _round_steps(self, checkpoint, controls, plan) -> Dict[str, Any]:
        """What the step list shows when round_plan is not the round at work: the saved round, or every declared step at 0%."""
        if checkpoint is None or checkpoint.get("state") in ("running", "publishing"):
            return round_progress.declared("unknown")
        completed = checkpoint.get("state") == "completed" and not controls["paused"]
        if "resume" not in checkpoint and (plan or not completed):
            return round_progress.declared("waiting")
        verified = ((controls.get("resume") or {}).get("identity") or [None])[0]
        if not plan and (not controls["paused"] or verified and verified == (checkpoint["resume"] or {}).get("compass_id")):
            saved = round_progress.view(self.root, alive=False)
            if saved and not saved.get("error"):
                return saved
        return round_progress.declared("unknown")

    def _training_view(self, control: bool) -> Dict[str, Any]:
        from dashboard_data import data_notices, round_detail, version_view
        from tools.training_page import _compass_status_id, _summary_workers, current_training

        farm = training_farm(self.root)
        built = training_built(self.root)
        try:   # per stage and per PC, in percent
            if isinstance(built.get("progress"), dict) and built["progress"].get("pct") is not None:
                built = {**built, "progress": {**built["progress"], "detail": round_detail(self.root)}}
        except Exception:  # noqa: BLE001
            pass
        progs = programs(self.root)
        round_view = built.get("round_process")
        checkpoint, current = current_training(self.root)
        st = checkpoint or {}
        controls = self._training_controls(control)
        matched = bool(round_view and round_view.get("started_s") == st.get("started_s")
                       and round_view.get("dispatch_id") == st.get("dispatch_id")
                       and round_view.get("compass_id") == _compass_status_id(st))
        if isinstance(round_view, dict) and round_view.get("state") in ("running", "publishing"):
            running = matched and current
            outcome_work = {}
            checked = training_stage_processes(self.root, round_view, outcome_work=outcome_work) if running else {}
            if outcome_work:
                stages = round_view["stages"]
                round_view = {**round_view, "stages": {**stages, "cow replay": {**stages["cow replay"],
                              "outcome_work": outcome_work}}}
            built = {**built, "round_process": {**round_view, "process_running": running,
                     "process_other": bool(current and not matched),   # a newer round than this cached report
                     "process_checked_s": time.time(), "stage_processes": checked}}
            if not running:
                built["rounds"] = [{**row, "verdict": "interrupted"} if row.get("verdict") == "running" else row
                                   for row in built.get("rounds", [])]
        try:
            notices = data_notices(self.root)
        except Exception:  # noqa: BLE001
            notices = None
        try:   # the pool panel and its controls read the coordinator's current contact on every look
            farm = _summary_workers(self.root, farm)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        farm = with_worker_rows(self.root, farm)
        if isinstance(built.get("round_process"), dict):   # a Compass step runs in this PC's own training process
            own = next((row["name"] for row in farm["workers"] or () if row["id"] == farm.get("coordinator")), None)
            built = {**built, "round_process": compass_steps.describe(
                self.root, built["round_process"], computer=f"{own or os.environ.get('COMPUTERNAME') or 'This PC'} (coordinator)")}
        plan = None
        if (round_view or {}).get("compass_id") or _compass_status_id(st):
            resume = controls.get("resume") or {}
            saved = resume.get("identity") or []
            can_show = current or st.get("state") == "completed" and not controls["paused"] or (
                saved and round_view and saved[0] == round_view.get("compass_id") and saved[2] == round_view.get("started_s"))
            plan = round_progress.view(self.root, alive=current) if matched and can_show else None
            if plan and not plan.get("error") and (
                    plan["compass_id"] != round_view["compass_id"] or plan["started_s"] != round_view["started_s"]
                    or plan["dispatch_id"] != round_view.get("dispatch_id")):
                plan = None
            brief = round_progress.brief(plan)
            observed = (built.get("progress") or {}) if current and brief.get("pct") is not None else {}
            built = {**built, "round_plan": plan, "progress": {**observed, **brief}}
        built = {**built, "round_steps": self._round_steps(checkpoint, controls, plan)}
        return {**built, "worker_farm": farm, **controls, "checkpoint_unavailable": checkpoint is None, "data_notices": notices,
                "warnings": dashboard_warnings(self.root, farm, progs), "version": version_view(self.root, progs, STARTED_MS)}

    def do_GET(self):  # noqa: N802
        if not self._host_ok():
            return self._send(403, b"forbidden host", "text/plain")
        path = self.path.split("?")[0].rstrip("/") or "/"
        if not self._known():   # before anything of this folder is read
            return self._json(403, {"message": "Load this page again and enter the PIN."}) if path.startswith("/api/") else self._pin_page(403)
        if self._other_copy():
            return self._json(409, {"message": OTHER_COPY}) if self.headers.get("X-Desk-Copy") else self._send(409, OTHER_COPY.encode(), "text/plain; charset=utf-8")
        q = self.path.split("?", 1)[1] if "?" in self.path else ""
        env = "live" if "env=live" in q else "demo" if "env=demo" in q else self.env
        if path in ("/favicon.ico", "/logo-64.png", "/logo-180.png", "/logo.png"):
            name = "logo-64.png" if path == "/favicon.ico" else path[1:]
            return self._send(200, (HTML.parent / name).read_bytes(), "image/png")
        if path in ("/", "/sample", "/index.html", "/trading", "/strategies"):   # one file, one page of the menu each
            body = _page_bytes(HTML, self.token if self._local() else "")
            return self._send(200, body, "text/html; charset=utf-8")
        if path == "/dashboard-polling.js":
            return self._send(200, POLLING_JS.encode("utf-8"), "text/javascript; charset=utf-8")
        if path == "/dashboard-settings.js":
            head = b"window.DESK_SETTINGS = " + dumps(gear_store.for_browser(self.root)) + b";\n"
            return self._send(200, head + STRATEGIES_JS.read_bytes() + SOURCES_JS.read_bytes() + PANELS_JS.read_bytes()
                              + GEAR_JS.read_bytes() + (GEAR_JS.parent / "settings_share.js").read_bytes(),
                              "text/javascript; charset=utf-8")
        if path == "/strategy-pictures.json":   # made once by strategy_pictures.py; the page reads it when the cards are drawn
            try:
                return self._send(200, PICTURES_JSON.read_bytes(), "application/json")
            except OSError:
                return self._send(404, b"{}", "application/json")
        if path == "/setup":
            head = GEAR_HTML.read_bytes().partition(b'<main class="ds-page">')[0].replace("· Settings".encode(), "· First setup".encode())
            return self._send(200, _with_logo(head + SETUP_HTML.read_bytes()), "text/html; charset=utf-8")   # the Settings page's head and menu
        if path == "/api/setup":
            try:
                return self._json(200, first_start.view(self.root, self.server.data_sources, listening=self.phone))
            except (OSError, ValueError, TypeError, KeyError) as e:
                return self._json(503, {"message": f"This folder could not be read ({type(e).__name__})."})
        if path == "/settings":
            return self._send(200, _with_logo(GEAR_HTML.read_bytes()), "text/html; charset=utf-8")
        if path == PORTABLE:
            if not self._local() or not self._host_ok():
                return self._json(403, {"message": "Download portable settings on this PC."})
            from dashboard import settings_transfer
            try:
                return self._json(200, settings_transfer.export(self.root))
            except gear_store.Refused as refused:
                return self._json(refused.code, {"message": str(refused)})
            except OSError:
                return self._json(503, {"message": "Portable settings are unavailable."})
        if path == STRATEGIES:
            return self._strategies(q)
        if path == "/api/settings":
            try:
                return self._settings_get(q)
            except (OSError, ValueError, TypeError, KeyError) as e:
                return self._json(503, {"message": f"The settings could not be read ({type(e).__name__})."})
        if path == "/api/data-sources":   # what the Market Data Engine's panel shows; it changes nothing
            old = (parse_qs(q).get("old") or [None])[0]
            try:
                return self._json(200, self.server.data_sources.series(old) if old else self.server.data_sources.view(local=self._local()))
            except (OSError, ValueError, TypeError, KeyError) as e:
                return self._json(503, {"message": f"The data sources could not be read ({type(e).__name__})."})
        if path == "/api/engine":   # what the panels of Home say about the One Engine; read only
            try:
                return self._json(200, engine_view.catalog() if "catalog=1" in q.split("&") else
                                  engine_view.view(self.root, self.demo_root if self.demo_root is not None else self.root / "logs" / "paper_lab"))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
                return self._json(503, {"message": f"The engine's own records could not be read ({type(e).__name__})."})
        if path == "/api/live/variants":
            from tools import live_copy

            preview = getattr(live_copy, "variants", None)
            if not callable(preview):
                return self._json(503, {"message": "Exact Demo variant evidence is unavailable in this dashboard build."})
            try:
                selected = parse_qs(q, max_num_fields=4).get("selected", [None])[0] if len(q) <= 1024 else None
                return self._json(200, refuse_for_live(self.root, preview(self.root, selected=selected)))
            except (OSError, ValueError, TypeError, KeyError):
                return self._json(503, {"message": "The saved Demo variants could not be verified."})
        if path == "/api/status":
            query = q.split("&")
            graph_only = "graph=1" in query
            summary = "graph=0" in query
            compact = summary and "details=0" in query
            try:
                root = self.demo_root if env == "demo" and self.demo_root is not None else self.root
                if "opening=1" in query:
                    lab = root if self.demo_root is not None else root / "logs" / "paper_lab"
                    board_file = lab / "board.json"
                    board = _desk_file(board_file, _stamp(board_file)) if env == "demo" else {}
                    positions = board.get("positions")
                    states = [{"id": p["id"], "running": p.get("running")} for p in programs(self.root)]
                    return self._json(200, {"meta": {"env": env}, "programs": states,
                                            "positions": [{"stop_confirmed": p.get("stop_confirmed")}
                                                          for p in positions if isinstance(p, dict)]
                                            if isinstance(positions, list) else [],
                                            "positions_available": isinstance(positions, list),
                                            "paper_lab": {"accounts": [
                                                {k: a.get(k) for k in ("name", "control", "value", "money")}
                                                for a in board["accounts"] if isinstance(a, dict)
                                            ]} if isinstance(board.get("accounts"), list) else None,
                                            "training": auto_train.banner(self.root)})
                if graph_only:
                    return self._poll_json(f"graph/{env}", lambda: {"architecture": _status_graph(self.root, env, root)})
                feed = f"status/{env}/" + ("compact" if compact else str(summary))
                view = (self.server.prepare(feed, _PreparedJson, self._desk_status, root, env, summary, compact,
                                            first=self.headers["X-Desk-Revision"] == "full")
                        if summary and self.headers.get("X-Desk-Revision") else self._desk_status(root, env, summary, compact))
                if view is None:
                    return self._json(202, {"preparing": True})
            except Exception as e:  # noqa: BLE001  a half-written file must not kill the page
                view = {"sample": False, "error": f"{type(e).__name__}: {e}",
                        "meta": {"status": "no_data", "mode": "unknown", "env": env}}
                feed = ""
            return self._json(200, view, feed=feed)
        if path == "/training":   # every round and test on one page
            token = self.token if self.control is not None and self._local() else ""
            body = _page_bytes(TRAINING_HTML, token)
            return self._send(200, body, "text/html; charset=utf-8")
        if path == "/api/training/claude":
            from dashboard import strategy_manager, training_page

            try:
                seen = strategy_manager._state(self.root)
            except OSError:
                seen = ""
            can = bool(seen and self._settings_token() and (self._local() or self.server.pin.status()["set"]))
            return self._json(200, {**training_page.claude_view(self.root), "seen": seen, "can": can})
        if path == "/api/training/cleanup":
            return self._json(200, {"available": False, "message": "Desk-specific clean-up is unavailable."})
        if path == "/api/training/market-downloads":
            try:
                status = self.server.market_downloads.status()
            except (OSError, ValueError):
                return self._json(503, {"error": "Market download status unavailable"})
            # automatic: the check really looked in the last minutes, and the operator has not switched it off
            looked = status.get("checked_s")
            automatic = bool(status.get("daily") and (status.get("looking") or looked and time.time() - looked < 180))
            return self._json(200, {**status, "automatic": automatic})
        if path == "/api/training" and "activity=1" in q.split("&"):
            try:
                from tools.training_page import training_activity
                query = parse_qs(q)
                after = query.get("after", ["0"])[0]
                cursor = int(after) if after.isascii() and after.isdecimal() and len(after) <= 15 else 0
                lanes = query.get("lanes", ["{}"])[0]
                try:
                    lane_cursors = json.loads(lanes) if len(lanes) <= 1024 else {}
                except (ValueError, RecursionError):
                    lane_cursors = {}
                receipts = query.get("receipts", ["{}"])[0]
                try:
                    receipt_cursors = json.loads(receipts) if len(receipts) <= 1024 else {}
                except (ValueError, RecursionError):
                    receipt_cursors = {}
                pause_observed_s = time.time()
                return self._json(200, training_activity(self.root, query.get("attempt", [None])[0], cursor,
                                                         bool(auto_train.paused(self.root)),
                                                         lane_cursors if isinstance(lane_cursors, dict) else {},
                                                         pause_observed_s,
                                                         receipt_cursors if isinstance(receipt_cursors, dict) else {}))
            except (OSError, ValueError, TypeError):
                return self._json(200, {"error": "Training activity unavailable"})
        if path == "/api/positions":   # one Demo account's or Live's positions with their decision records; read-only
            try:
                from dashboard_data import _market_positions, demo_positions, live_positions
                if env == "live":   # with how many of its open positions have a stop that OKX confirmed
                    return self._poll_json("positions/live", lambda root: {**live_positions(root), "stops_confirmed": sum(
                        bool(p.get("stop_confirmed")) for p in _market_positions(root / "state" / "live_state.json", None, 0))}, self.root)
                name = (parse_qs(q).get("account") or [""])[0]
                lab = self.demo_root if self.demo_root is not None else self.root / "logs" / "paper_lab"
                return self._json(200, demo_positions(lab, name), feed=f"positions/demo/{name}")
            except Exception as e:  # noqa: BLE001  a half-written file must not kill the page
                return self._json(200, {"error": f"{type(e).__name__}: {e}", "open": [], "closed": []})
        if path == "/api/training":   # the heavy part (2.6 s) is kept TRAINING_CACHE_S; pause and status stay fresh
            try:
                if "live=1" in q.split("&"):   # the Live view tab. GET only, same as the other training reads
                    from dashboard.live_view import live_training, _clean_round_id
                    asked = parse_qs(q)
                    picked, strategy, coin = (asked.get(k, [""])[0] for k in ("round", "strategy", "coin"))
                    return self._json(200, live_training(self.root, _clean_round_id(picked), strategy, coin))
                if "opening=1" in q.split("&"):
                    path = self.root / "state" / "auto_train.json"
                    stamp = checkpoint_version(path)
                    saved = training_summary_state(path)
                    return self._json(200, {"saved_s": checkpoint_time(stamp) if saved and stamp == checkpoint_version(path) else None,
                                            "state": saved.get("state"), "step": saved.get("step"),
                                            "paused": bool(auto_train.paused(self.root))})
                if "worker_progress=1" in q.split("&"):
                    return self._poll_json("worker-progress", training_worker_progress, self.root)
                if "replay_findings=1" in q.split("&"):
                    return self._poll_json("replay-findings", self._training_replay_findings)
                if "enrollment=1" in q.split("&"):
                    from tools.training_page import training_enrollment

                    return self._json(200, {"enrollment": training_enrollment(self.root)})
                control = self.control is not None and self._local() and bool(self.token)
                if "controls=1" in q.split("&"):
                    return self._json(200, self._training_controls(control))
                if "summary=1" in q.split("&"):
                    return self._poll_json(f"training-summary/{control}", self._training_summary, control)
                return self._poll_json(f"training/{control}", self._training_view, control)
            except Exception as e:  # noqa: BLE001  a half-written file must not kill the page
                return self._json(200, {"error": f"{type(e).__name__}: {e}"})
        if path == "/training/file":   # a report of logs/training, as text; a plain name only, nothing else
            from tools.training_page import FILES
            name = (parse_qs(q).get("name") or [""])[0]
            f = self.root / "logs" / "training" / name
            if not FILES.match(name) or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            with open(f, "rb") as fh:   # a long log: its last part
                fh.seek(max(0, fh.seek(0, 2) - REPORT_MAX))
                return self._send(200, fh.read(), "text/plain; charset=utf-8")
        if path.startswith("/fonts/"):   # the page's own fonts from dashboard/fonts: a plain.woff2 or.ttf name only
            name = path[len("/fonts/"):]
            f = FONTS / name
            if not FONT_NAME.fullmatch(name) or not f.is_file() or f.resolve().parent != FONTS.resolve():
                return self._send(404, b"not found", "text/plain")   # and never a file outside that folder
            return self._send(200, f.read_bytes(), FONT_TYPES[f.suffix.lower()], cache="max-age=604800")
        if path == "/api/sample":
            view = sample_view()
            view["architecture"] = with_steps(view["architecture"], sample_activity(view["generated_ms"]))
            return self._json(200, view)
        if path == "/api/bots":
            if self.control is None or not self._local():   # a phone only looks: the page then hides the buttons
                return self._json(200, {"control": False})
            state = self.control.control_status() if isinstance(self.control, BotControl) else self.control.status()
            return self._json(200, {"control": True, **state})
        if path == "/api/live/choices":
            if not isinstance(self.control, BotControl) or not self._local():
                return self._json(200, {})
            try:
                return self._poll_json("live-choices/local", self.control.live_choices)
            except Exception:
                return self._json(503, {"error": "Live choices unavailable"})
        if path == "/api/live/ways":
            if not isinstance(self.control, BotControl) or not self._local() or not self._host_ok():
                return self._json(403, {"message": "Put on Live is available on the desk PC itself."})
            try:
                return self._json(200, {"ways": self.control.live_ways()})
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                return self._json(503, {"message": "Demo's accounts could not be verified."})
        if path == "/api/live/models":
            if not isinstance(self.control, BotControl) or not self._local() or not self._host_ok():
                return self._json(403, {"message": "Open the dashboard on this PC to see saved models."})
            try:
                return self._json(200, self.control.saved_models())
            except (OSError, ValueError, TypeError, RuntimeError):
                return self._json(503, {"message": "Saved models could not be verified."})
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        path = self.path.split("?")[0].rstrip("/")
        if path == "/unlock":
            return self._unlock()
        if self.control is None or path not in ("/api/bot/start", "/api/bot/stop", "/api/shutdown", "/api/live/start-confirmation",
                                                "/api/training/pause", "/api/training/resume", "/api/training/force",
                                                "/api/training/market-downloads", "/api/training/cleanup",
                                                "/api/workers/pause", "/api/workers/resume", "/api/workers/pool", "/api/workers/display",
                                                "/api/live/strategy", "/api/hardware/tick", "/api/demo/account/delete", "/api/demo/account/all", STRATEGIES,
                                                "/api/settings", "/api/settings/action", "/api/settings/pin", "/api/settings/unlock", PORTABLE):
            return self._read_only()
        port = self.server.server_address[1]
        origin = self.headers.get("Origin")
        settings = path.startswith("/api/settings")
        if settings and not self._local():   # a device --phone lets in: only this page's own address may ask, with its own token
            refused = not self._settings_token() or self.headers.get("X-Desk-Token") != self._settings_token() or (
                origin != f"http://{self.headers.get('Host', '')}")
        else:
            refused = (not self._local() or not self._host_ok() or not self.token or self.headers.get("X-Desk-Token") != self.token
                       or (origin and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")))
        if refused:
            return self._json(403, {"ok": False, "message": "Refused: only the buttons on this dashboard may do this."})
        if self._other_copy():
            return self._json(409, {"ok": False, "message": OTHER_COPY})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0:
            return self._json(400, {"ok": False, "message": "invalid request"})
        if n > ({STRATEGIES: 650_000, PORTABLE: 64_000}.get(path, 4096) if self._local() else 4096):
            return self._json(413, {"ok": False, "message": "too large"})
        self._unread = False
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, RecursionError):
            return self._json(400, {"ok": False, "message": "invalid request"})
        if settings:
            return self._settings_post(path, body)
        if path == "/api/shutdown":   # the tray's Restart: this dashboard server ends itself, nothing else
            restart = isinstance(body, dict) and body.get("restart") is True   # a round is its own process; one that stops resumes
            if not restart and (runlock.is_locked(auto_train.lock_file(self.root)) or
                                auto_train._read(auto_train.status_file(self.root)).get("state") == "running"):
                return self._json(409, {"ok": False, "message": "A training round runs: restart the dashboard after it."})
            self.server.restart_asked = True   # main then ends with RESTART_EXIT, so its window closes
            self.server.end_asked = "restart" if restart else "stop"   # only for the lifecycle line
            self._json(200, {"ok": True, "message": "The dashboard stops now; the tray starts it again."})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            _lifecycle(f"{self.server.end_asked} requested")
            return None
        if path == "/api/training/cleanup":   # the daily run, now; the page's token exists on the desk PC only
            if body != {}:
                return self._json(400, {"ok": False, "message": "Invalid clean-up request."})
            return self._json(409, {"ok": False, "message": "Desk-specific clean-up is unavailable."})
        if path == "/api/training/market-downloads":
            if isinstance(body, dict) and body.keys() == {"cmom_daily_enabled"}:
                enabled = body["cmom_daily_enabled"]
                if type(enabled) is not bool:
                    return self._json(400, {"ok": False, "message": "Invalid CMOM download preference."})
                try:
                    self.server.market_downloads.set_cmom_enabled(enabled)
                except gear_store.Refused as refused:
                    return self._json(refused.code, {"ok": False, "message": str(refused)})
                except OSError:
                    return self._json(503, {"ok": False, "message": "Could not save the CMOM download preference."})
                return self._json(200, {"ok": True, "enabled": enabled})
            if body != {}:
                return self._json(400, {"ok": False, "message": "Invalid market download request."})
            started = self.server.market_downloads.start()
            return self._json(202, {"ok": True, "message": "Update started." if started else "Update already running."})
        if path.startswith("/api/training/"):
            _training_memo.clear()   # the operator's button shows on the next look, not a minute later
        if path == "/api/training/force":
            if not isinstance(body, dict):
                return self._json(400, {"ok": False, "message": "invalid request"})
            why = _force_checkpoint_block(self.root) if auto_train.paused(self.root) is None else None
            if why:
                force = {**self._training_controls(True)["force"], "can_request": False, "message": why}
                return self._json(409, {"ok": False, "message": why, "force": force})
            code, msg, force = auto_train.scheduler.request_force(self.root, time.time(), wake=self.server.force_wake.set)
            return self._json(code, {"ok": code in (200, 202), "message": msg, "force": force})
        if path == "/api/training/resume":
            identity = body.get("identity") if isinstance(body, dict) else None
            ok, msg = auto_train.resume_paused_round(self.root, identity)
            if ok:
                self.server.force_wake.set()
            return self._json(202 if ok else 409, {"ok": ok, "message": msg})
        if path == "/api/training/pause":
            guard = runlock.acquire(auto_train.scheduler.dispatch_lock(self.root), attempts=5)
            if guard is None:
                return self._json(409, {"ok": False, "message": "The scheduler is checking Training. Try again shortly."})
            try:
                msg = auto_train.pause(self.root)
            finally:
                runlock.release(guard)
            return self._json(200, {"ok": True, "message": msg})
        if path == "/api/workers/display":   # a worker's shown name and icon only; ids, fingerprints and lanes never change
            if not isinstance(body, dict) or not isinstance(body.get("role"), str) or not WORKER_ROLE.fullmatch(body["role"]):
                return self._json(400, {"ok": False, "message": "Invalid worker"})
            name, icon = body.get("name"), body.get("icon")
            if not isinstance(name, str) or not WORKER_NAME.fullmatch(name.strip()) or icon not in WORKER_ICONS:
                return self._json(400, {"ok": False, "message": "Use 1 to 24 letters, digits, spaces, dots or dashes, and a laptop or desktop icon."})
            try:
                with _worker_display_lock:
                    shown = worker_display(self.root)
                    if body["role"] not in shown and len(shown) >= 16:
                        return self._json(409, {"ok": False, "message": "Too many saved worker names."})
                    shown[body["role"]] = {"name": name.strip(), "icon": icon}
                    atomic_write(self.root / WORKER_DISPLAY, json.dumps(shown, indent=1, sort_keys=True))
            except OSError:
                return self._json(503, {"ok": False, "message": "The dashboard could not save this worker display."})
            return self._json(200, {"ok": True, "message": f"Shown as {name.strip()}."})
        if path == "/api/workers/pool":
            from tools.worker_farm import controller

            if not isinstance(body, dict):
                return self._json(400, {"ok": False, "message": "Invalid worker request"})
            enrollment_only = body.get("enrollment_only", False)
            if type(enrollment_only) is not bool:
                return self._json(400, {"ok": False, "message": "Invalid worker request"})
            try:
                until = controller.pool_control(self.root, body.get("action"), body.get("fingerprint"),
                                                enrollment_only=enrollment_only)
            except (OSError, ValueError) as error:
                return self._json(409, {"ok": False, "message": str(error)})
            _training_memo.clear()
            said = {}
            if body.get("action") == "sync" and not enrollment_only:
                from workers import update as worker_update

                try:
                    said["message"] = worker_update.ask(self.root)
                except (OSError, ValueError) as error:
                    said["message"] = f"The data check was asked, but the version could not be read ({error})."
                self.server.force_wake.set()   # the Training watcher does the update in its next look, now
            return self._json(200, {"ok": True, "enroll_until": until, **said})
        if path.startswith("/api/workers/"):   # the operator's Pause / Resume workers; the round goes on as it is
            _training_memo.clear()
            code, msg = workers_pause(self.root, path.endswith("pause"))
            return self._json(code, {"ok": code == 200, "message": msg})
        if path == "/api/hardware/tick":   # the operator's Done on a hardware line; writes only state/hardware_ticks.json
            from tools import robustness
            code, msg = robustness.tick(self.root, body.get("item") if isinstance(body, dict) else None)
            return self._json(code, {"ok": code == 200, "message": msg})
        if path == "/api/demo/account/delete":
            lab = self.demo_root if self.demo_root is not None else self.root / "logs" / "paper_lab"
            try:
                code, msg = remove_account(self.root, lab, body, "this PC")
            except (OSError, ValueError) as error:
                code, msg = 503, f"Not deleted: Demo's books or the request could not be read or saved ({type(error).__name__})."
            return self._json(code, {"ok": code == 200, "message": msg})
        if path == "/api/demo/account/all" and isinstance(self.control, BotControl):
            code, msg = self.control.ask_all()
            return self._json(code, {"ok": code == 200, "message": msg})
        if path == "/api/live/strategy":   # stores Live's next choice only; nothing starts
            if not isinstance(body, dict) or "variant" in body and not isinstance(body["variant"], dict):
                return self._json(400, {"ok": False, "message": "invalid request"})
            if "model_action" in body and isinstance(self.control, BotControl):
                if "variant" in body or "account" in body:
                    return self._json(400, {"ok": False, "message": "Choose one Live selection."})
                code, msg = self.control.save_live_model(body)
                return self._json(code, {"ok": code == 200, "message": msg})
            options = {"variant": body["variant"]} if "variant" in body else {}
            code, msg = self.control.put_on_live(body.get("account"), body.get("confirm"), **options)
            return self._json(code, {"ok": code == 200, "message": msg})
        if path == "/api/live/start-confirmation":
            if (not isinstance(self.control, BotControl) or not isinstance(body, dict)
                    or body.keys() != {"saved_model_revision"}):
                return self._json(400, {"ok": False, "message": "Review the saved Live model before Start."})
            code, result = self.control.start_confirmation(body["saved_model_revision"])
            return self._json(code, result)
        env = body.get("env") if isinstance(body, dict) else None
        if path.endswith("start") and env == COLLECTOR:
            code, msg = self.control.start_collector()
        elif path.endswith("start"):
            if not isinstance(body, dict) or "variant" in body and not isinstance(body["variant"], dict):
                return self._json(400, {"ok": False, "message": "invalid request"})
            options = {"variant": body["variant"]} if "variant" in body else {}
            if "saved_model_revision" in body:
                if not isinstance(body["saved_model_revision"], str) or not isinstance(self.control, BotControl):
                    return self._json(400, {"ok": False, "message": "invalid saved model revision"})
                options["saved_model_revision"] = body["saved_model_revision"]
            if "manual_start_id" in body:
                if not isinstance(body["manual_start_id"], str) or not isinstance(self.control, BotControl):
                    return self._json(400, {"ok": False, "message": "Invalid Live Start confirmation."})
                options["manual_start_id"] = body["manual_start_id"]
            code, msg = self.control.start(env, body.get("confirm"), body.get("leverage"), body.get("exit_rule"),
                                           body.get("strategy"), body.get("entry"), body.get("account"),
                                           body.get("pick"), **options)
        else:
            code, msg = self.control.stop(env)
        return self._json(code, {"ok": code == 200, "message": msg})

    def _read_only(self):
        self._send(405, b"read-only dashboard", "text/plain")

    do_PUT = do_DELETE = do_PATCH = _read_only  # noqa: N815


class _Server(ThreadingHTTPServer):
    # Windows SO_REUSEADDR lets a second server bind the same port and steal requests; refuse instead.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True
    request_queue_size = 32
    report_workers = 3

    def __init__(self, address, handler):
        self.force_wake = threading.Event()
        self.market_downloads = MarketDownloads(handler.root)
        self.data_input = data_input.DataInput(handler.root)
        self.data_sources = data_sources.DataSources(handler.root)
        self.pin = gear_pin.Gate(handler.root)
        self.feed_lock = threading.Lock()
        self.feed_revisions = OrderedDict()
        self.report_jobs = {}
        self._reports = SimpleQueue()
        self._report_threads = []
        super().__init__(address, handler)
        for index in range(self.report_workers):
            worker = threading.Thread(target=self._run_reports, name=f"dashboard-report-{index}", daemon=True)
            worker.start()
            self._report_threads.append(worker)

    def server_bind(self):
        if self.server_address[1] and first_start.taken(self.server_address[1]):
            raise OSError(errno.EADDRINUSE, "another program has this port")
        super().server_bind()

    def server_close(self):
        while self._report_threads:
            self._report_threads.pop()
            self._reports.put(None)
        super().server_close()

    def prepare(self, name, build, *args, first=False):
        """One build of a report at a time, shared across tabs. The request waits for it, at most REPORT_WAIT_S (then None).
        A page that just opened (first) gets the last good one marked with its time (older): at once up to REPORT_KEPT_S old,
        else when the new one is not ready within the wait. Only for a page that shows that mark."""
        until, good = time.monotonic() + REPORT_WAIT_S, None
        while (now := time.monotonic()) < until:
            with self.feed_lock:
                future, served, good = self.report_jobs.get(name, (None, None, None))
                if future is not None and future.done() and (now - served < 1 if served is not None else now - future.made < REPORT_UNSEEN_S):
                    self.report_jobs[name] = future, served if served is not None else now, None
                    return future.result()
                if future is None or future.done():
                    if served == float("-inf"):   # an owner's action: nothing from before it comes back
                        good = None
                    elif future and not future.exception():
                        good = future
                    future = Future()
                    self.report_jobs[name] = future, None, good
                    self._reports.put((future, build, args))
                elif served == float("-inf"):
                    good = None
            if first and good and now - good.made < REPORT_KEPT_S:
                break
            wait_for([future], until - now)
        if not (first and good):
            return None
        report = copy(good.result())
        report.older = int((time.time() - (time.monotonic() - good.made)) * 1000)
        return report

    def _run_reports(self):
        while (job := self._reports.get()) is not None:
            self._build_report(*job)

    @staticmethod
    def _build_report(future, build, args):
        try:
            result = build(*args)
            future.made = time.monotonic()
            future.set_result(result)
        except Exception as error:  # noqa: BLE001  propagate to the feed's normal read error handling
            future.made = time.monotonic()
            future.set_exception(error)

    def invalidate_reports(self):
        with self.feed_lock:
            for name in ("status/demo/True", "status/live/True", "status/demo/compact", "status/live/compact",
                         "training/True", "training/False", "training-summary/True", "training-summary/False",
                         "positions/live", "worker-progress", "live-choices/local"):
                job = self.report_jobs.get(name)
                if job:
                    self.report_jobs[name] = job[0], float("-inf"), None


def _force_checkpoint_block(root: Path) -> str | None:
    """An ordinary round's saved checkpoint takes priority over a new request."""
    try:
        status = auto_train.training_store.read_fields(auto_train.status_file(root), (("resume", "frozen_copy"), ("origin",)))[0]
    except (OSError, ValueError, auto_train.sqlite3.Error):
        return "Checkpoint could not be verified."
    if status.get("resume") and status.get("origin") != "owner_force":
        return "A stopped round goes on by itself first."
    return None


def make_server(port: int = DEFAULT_PORT, root: Path = ROOT, env: str = "demo",
                demo_root: Path | None = None, control: Optional[BotControl] = None,
                phone: bool = False) -> ThreadingHTTPServer:
    phone = phone and gear_pin.Gate(root).status()["set"]   # no PIN: only this PC, whoever asked for it
    handler = type("BoundHandler", (Handler,), {"root": Path(root), "env": env, "demo_root": demo_root, "phone": phone,
                                                "control": control, "token": secrets.token_urlsafe(24),
                                                "settings_token": secrets.token_urlsafe(24)})
    return _Server(("0.0.0.0" if phone else "127.0.0.1", port), handler)


def console_to_log(root: Path = ROOT) -> Path:
    """the dashboard runs without a window (pythonw): what it prints, and its errors, go to
    logs/dashboard_console.log, rolled as the bots' console logs (above CONSOLE_MAX it is kept once as
    dashboard_console_old.log at the next start). The tray's "Open dashboard log" opens it."""
    log = console_log("dashboard", root)
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() and log.stat().st_size > CONSOLE_MAX:
        log.replace(log.with_name("dashboard_console_old.log"))
    out = open(log, "a", encoding="utf-8", buffering=1)   # line by line, so a crash leaves its last lines
    sys.stdout = sys.stderr = out
    return log


@lru_cache(maxsize=1)
def process_created() -> int:
    """This process's creation time as Windows gives it (UTC FILETIME, 100 ns since 1601; 0 elsewhere). With the pid
    it names this process exactly, also after its pid is reused or the clock changes (tray.py --desktop-dashboard)."""
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32")   # its own instance: no argtypes change for other users of kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        times = [wintypes.FILETIME() for _ in range(4)]
        if k.GetProcessTimes(k.GetCurrentProcess(), *(ctypes.byref(t) for t in times)):
            return times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
    except Exception:  # noqa: BLE001  never blocks a lifecycle line
        pass
    return 0


def _lifecycle(event: str, **fields) -> None:
    """One flushed lifecycle line (in console mode: dashboard_console.log). Never request data, exception text or the
    command line. An abrupt end (killed process, power loss) writes nothing: a "listening" line without a later
    "stopped/restarting/interrupted/error" line from the same pid is that evidence. created= is the process's own
    creation FILETIME, so a line names one process even when its pid is reused."""
    extra = "".join(f" {k}={v}" for k, v in fields.items())
    try:
        print(f"--- dashboard {event} {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} ppid={os.getppid()} "
              f"created={process_created()}{extra} ---", flush=True)
    except Exception:  # noqa: BLE001  a diagnostic line never blocks a request or the shutdown
        pass


def _home_address() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # sends nothing: it only asks Windows which of its addresses faces the network
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


def _start_tray() -> None:
    """The icon beside the clock, a program of its own; when one runs already the new one ends by itself."""
    subprocess.Popen([sys.executable, str(ROOT / "tray.py")], cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def sync_demo_history(root: Path, stop: threading.Event) -> None:
    from config import load_settings
    from okx_client import OkxClient
    from trade_history import refresh

    settings = load_settings(root / "settings.json")
    client = OkxClient(**settings["okx"], env="demo", read_only=True)
    log_dir, _ = env_paths(root, settings, "demo")
    if not client.has_credentials:
        return
    while not stop.is_set():
        try:
            refresh(client, log_dir)
        except Exception as error:
            print(f"Demo history refresh failed ({type(error).__name__}); retrying in 120 seconds.",
                  file=sys.stderr, flush=True)
        stop.wait(120)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dashboard for the OKX desk with Start/Stop buttons (it never places orders itself).")
    ap.add_argument("--port", type=int, help=f"this port and no other (default {DEFAULT_PORT}, or a free one when that is taken)")
    ap.add_argument("--sample", action="store_true", help="open the SAMPLE preview instead of the live view")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--env", choices=ENVS, default="demo", help="which desk to show first (default demo)")
    ap.add_argument("--demo-root", type=Path, default=None, help="show Demo data from another desk folder")
    ap.add_argument("--sync-demo-history", action="store_true", help="read Demo trade history every two minutes")
    ap.add_argument("--no-control", action="store_true", help="hide the Start/Stop buttons (view only)")
    ap.add_argument("--phone", action="store_true", help="also show the pages to devices on the home network or VPN that give the PIN: view, and the settings without keys or Live")
    ap.add_argument("--tray", action="store_true", help="also show the icon beside the clock (Start Open Trading Engine.bat)")
    ap.add_argument("--console-log", action="store_true",
                    help="Write output to logs/dashboard_console.log when running without a window")
    a = ap.parse_args(argv)
    if a.console_log:
        console_to_log()
    _lifecycle("started")
    page = "sample" if a.sample else f"?env={a.env}" if first_start.note(ROOT).get("ready") else "setup"
    if a.port is None:   # the normal start: one dashboard per folder, on a port that nobody has
        for _ in range(50):   # one that just stops holds the lock a moment longer than its port
            only = runlock.acquire(runlock.lock_path("dashboard", ROOT))
            if only is not None or (first_start.note(ROOT).get("port") and first_start.taken(first_start.port(ROOT))):
                break
            time.sleep(0.2)
        if only is None:
            _lifecycle("already running", port=first_start.port(ROOT), exit=0)
            if a.tray:
                _start_tray()
            if not a.no_browser:
                webbrowser.open(first_start.page(ROOT, f"/{page}"))
            return 0
        a.port = first_start.free_port(ROOT)
        first_start.change(ROOT, port=a.port, id=first_start.note(ROOT).get("id") or secrets.token_hex(16))   # before it answers: a second start and the tray look here
        a.phone = a.phone or first_start.phone(ROOT)
    url = f"http://127.0.0.1:{a.port}/{page}"
    control = None if a.no_control or a.sample else BotControl(ROOT)
    try:
        # Demo's page is read from the paper lab's own folder: it writes there what a bot writes in the desk folder
        srv = make_server(a.port, env=a.env, demo_root=a.demo_root or ROOT / "logs" / "paper_lab",
                          control=control, phone=a.phone)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:   # not a busy port: say so, and claim no running dashboard
            _lifecycle("could not start", error=type(error).__name__, errno=error.errno, exit=1)
            return 1
        _lifecycle("port busy", port=a.port, exit=0)
        print(f"Port {a.port} is busy; the dashboard is probably already running. Opening {url}")
        if not a.no_browser:
            webbrowser.open(first_start.page(ROOT, f"/{page}", a.port))
        return 0
    if a.phone and not srv.RequestHandlerClass.phone:
        a.phone = False
        print("Other devices stay out: there is no PIN. Set it first: Settings, Changes from other devices.")
    if a.tray:
        _start_tray()
    _lifecycle("listening", address=f"{srv.server_address[0]}:{srv.server_address[1]}")
    print(f"Dashboard: {url}\n"
          f"Sample preview: http://127.0.0.1:{a.port}/sample\n"
          "Start and stop the Demo or Live bot with the buttons on the page. They run in the background, without\n"
          "windows; the page shows each one and its last lines. Stopping the dashboard (the tray) stops only it.")
    if a.phone:
        print(f"On your phone (at home or over your VPN), view, and settings with your PIN: http://{_home_address() or '<address of this laptop>'}:{a.port}/")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    if control is not None and not a.sample:   # forced closes have no history, so collect them from the start
        try:
            print(control.autostart() or "The liquidation collector already runs.")
        except Exception as e:  # noqa: BLE001  the page comes first
            print(f"The liquidation collector could not start: {type(e).__name__}: {e}")
    stop = threading.Event()
    gear_store.clear_drafts(ROOT)
    gear_store.apply(ROOT)   # the operator's display limits, in this process only
    if control is not None:
        threading.Thread(target=srv.data_input.watch, args=(stop,), name="data-input-waiting", daemon=True).start()
        threading.Thread(target=srv.market_downloads.watch, args=(stop,), name="market-download-schedule",
                         daemon=True).start()
    if a.sync_demo_history:
        threading.Thread(target=sync_demo_history, args=(a.demo_root or ROOT, stop), daemon=True).start()
    if control is not None and config.AUTO_TRAIN:
        print("Training starts by itself when needed, in the background (to switch off: AUTO_TRAIN in config.py).")
        threading.Thread(target=auto_train.watch, args=(ROOT, stop), kwargs={"wake": srv.force_wake}, daemon=True).start()
    ended, code = "stopped", None
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        ended = "interrupted"
    except BaseException as error:
        ended, code = f"error {type(error).__name__}", 1   # re-raised: Python then exits 1
        raise
    finally:
        stop.set()
        srv.force_wake.set()
        srv.server_close()
        if code is None:   # The launcher can exit after a tray restart.
            code = RESTART_EXIT if getattr(srv, "restart_asked", False) else 0
        asked = getattr(srv, "end_asked", None)   # a plain Stop also exits RESTART_EXIT, so name what was asked
        _lifecycle("restarting" if asked == "restart" else ended, exit=code, **({"asked": asked} if asked else {}))
    return code


if __name__ == "__main__":
    sys.exit(main())
