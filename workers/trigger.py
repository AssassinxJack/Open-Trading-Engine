"""The release event. When the coordinator's verified worker-release copy writes its approval receipt, this sends
that exact approved bundle to the publisher once. A raw code change never publishes anything.

The receipt is <auth root>/approvals/release.json, written only by the coordinator's verified copy. It counts only when
it and its folders up to the auth root pass the same pinned-writer check as the desks' authorization (a receipt in
mutable runtime state never counts):
  {"schema": 1, "release_id", "sha256", "zip": "<path inside the approved drop folder>", "roles": ["pool_lead", "worker_peer"]}
The publication record is state/b203_release_published.json. The same release and digest is published once; a
receipt without every field, a ZIP outside the approved folder or any failed check publishes nothing.
Data changes: every job's new input bytes make a new per-job snapshot that each desk must prove again before it gets
that job (controller.gate). Besides that, an approved data event
  {"schema": 1, "event", "inputs": "<exact snapshot ID>", "files": [<the exact changed files>], "roles": [...]})
(<auth root>/approvals/data.json, same check) asks each idle desk to fetch that exact snapshot ahead of any lease. The desk stages it side by side with the old data
(spool.materialize), checks every digest and only then writes its proof; a bad hash leaves the old data and no proof.
The request waits in the inbox, so a desk that reconnects later picks it up."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from state import atomic_write  # noqa: E402
from tools.worker_farm import launcher as ln  # noqa: E402
from tools.worker_farm import publish as pub  # noqa: E402
from tools.worker_farm import release as rel  # noqa: E402
from tools.worker_farm import spool as sf  # noqa: E402

APPROVED = "approvals/release.json"   # under the auth root
PUBLISHED = "state/b203_release_published.json"
DATA_APPROVED = "approvals/data.json"   # under the auth root
DATA_SENT = "state/b203_data_sent.json"
ROLES = {"pool_lead", "worker_peer"}
# These market data folders can be synced; other inputs stay scoped to the job.
DATA_FOLDERS = ("data/klines", "data/premium", "data/fundingRate", "data/metrics", "data/bookDepth")
FOLDER = "b203-approved"   # the only folder an approved ZIP may come from, under the engine root


def approval(auth_root, name, writers, trusted):
    """The receipt, only when it sits under the auth root and is owned and written only by the pinned writers."""
    path = sf.beneath(auth_root, name)
    if not path.is_file():
        return None
    if not trusted(path, writers, until=Path(auth_root)):
        raise PermissionError("the approval receipt is not owned and written only by the pinned writers")
    return sf.read(path)


def on_release_approved(root, share, auth_root, writers, *, publish=pub.publish, trusted=ln.owner_controlled):
    """Publish the approved bundle once. Returns what happened; never raises into Training."""
    root = Path(root)
    try:
        receipt = approval(auth_root, APPROVED, writers, trusted)
        if receipt is None:
            return {"published": False, "reason": "no approval receipt"}
        if (not isinstance(receipt, dict) or receipt.get("schema") != sf.SCHEMA
                or not isinstance(receipt.get("sha256"), str) or len(receipt["sha256"]) != 64
                or not isinstance(receipt.get("roles"), list) or not isinstance(receipt.get("zip"), str)):
            return {"published": False, "reason": "malformed approval receipt"}
        rel.validate_release_id(receipt.get("release_id"))
        folder = (root / FOLDER).resolve()
        zip_path = Path(receipt["zip"]).resolve()
        if not zip_path.is_relative_to(folder) or zip_path.name != f"okx-worker-{receipt['release_id']}.zip":
            return {"published": False, "reason": "the approved ZIP is outside the approved folder"}
        key = {"release_id": receipt["release_id"], "sha256": receipt["sha256"].lower(),
               "roles": sorted(receipt["roles"])}
        if sf.get(sf.beneath(root, PUBLISHED)) == key:
            return {"published": False, "reason": "already published"}
        publish(share, auth_root, zip_path, key["release_id"], key["sha256"], key["roles"], writers)
        sf.save(sf.beneath(root, PUBLISHED), key)
        return {"published": True, **key}
    except (OSError, ValueError, TypeError, rel.ReleaseError) as error:
        return {"published": False, "reason": f"refused: {type(error).__name__}: {str(error)[:200]}"}


def on_data_approved(root, share, auth_root, writers, allowed=DATA_FOLDERS, *, trusted=ln.owner_controlled):
    """Ask each named desk to stage the approved snapshot, once per event. allowed: a subset of DATA_FOLDERS; a
    manifest with any other file, or other files than the receipt names, is refused whole. Never raises."""
    root, share = Path(root), Path(share)
    try:
        receipt = approval(auth_root, DATA_APPROVED, writers, trusted)
        if receipt is None:
            return {"sent": False, "reason": "no data approval"}
        if (not isinstance(receipt, dict) or receipt.get("schema") != sf.SCHEMA
                or not isinstance(receipt.get("event"), str) or not receipt["event"]
                or not isinstance(receipt.get("roles"), list) or not receipt["roles"] or set(receipt["roles"]) - ROLES
                or not isinstance(receipt.get("files"), list) or not receipt["files"]):
            return {"sent": False, "reason": "malformed data approval"}
        stamp = sf.version(receipt.get("inputs"))
        manifest = sf.read(share / "snapshots" / f"{stamp}.json")
        if sf.digest(manifest) != stamp:
            return {"sent": False, "reason": "the snapshot does not match its ID"}
        if not allowed or set(allowed) - set(DATA_FOLDERS):
            return {"sent": False, "reason": "only the approved market data folders may sync"}
        prefixes = tuple(f"{a}/" for a in allowed)
        if any(not name.startswith(prefixes) for name in sf.names(manifest)):
            return {"sent": False, "reason": "the snapshot holds data outside the allowed folders"}
        if sf.names(receipt["files"]) != sf.names(manifest):
            return {"sent": False, "reason": "the snapshot is not exactly the approved files"}
        key = {"event": receipt["event"], "inputs": stamp, "roles": sorted(receipt["roles"])}
        if sf.get(sf.beneath(root, DATA_SENT)) == key:
            return {"sent": False, "reason": "already sent"}
        for role in key["roles"]:
            sf.save(sf.beneath(sf.lane(share, role, "inbox"), f"{stamp}.prepare"),
                    {"inputs": stamp, "event": key["event"]})
        sf.save(sf.beneath(root, DATA_SENT), key)
        return {"sent": True, **key}
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"sent": False, "reason": f"refused: {type(error).__name__}: {str(error)[:200]}"}


def data_synced(share, roles, stamp, release):
    """Per desk: True once it proved it holds this exact snapshot on this release."""
    from tools.worker_farm import controller
    return {role: controller.proven(share, role, {"inputs": stamp}, release) for role in sorted(roles)}


# The runtime share is a read-only source, never the worker's working directory.
_COIN = r"[A-Z0-9]{2,24}USDT"
_DATE = r"20\d\d-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?"
_MARKET = re.compile(
    rf"data/(?:New folder/)?(?P<dataset>fundingRate|metrics|klines|premium|bookDepth)/"
    rf"(?P<coin>{_COIN})/(?:(?P<interval>1m|4h|1d)/)?(?P=coin)-"
    rf"(?P<label>1m|4h|1d|fundingRate|metrics|bookDepth)-(?P<date>{_DATE})(?P<provisional>-provisional)?\.zip")
_PUBLIC_CSV = re.compile(
    rf"data/(?:(?:New folder/)?macro/(?:SP500|SPX|VIXCLS|VIX|DTWEXBGS|USD|FEARGREED|(?:FRED_)?(?:DGS2|DGS10|DFF)|"
    rf"COINBASE_BTCUSD|DVOL_BTC|STABLE_USDT|STABLE_USDC|BTC_DOMINANCE)\.csv"
    rf"|options/BTC_hourly\.csv|onchain/coinmetrics_btc_eth_daily\.csv|etf/farside_(?:btc|eth)_flows\.csv"
    rf"|Whale_alert/whale_hourly_flows\.csv|bybit/{_COIN}_ratio_1d\.csv|coinalyze/{_COIN}_daily\.csv"
    rf"|m2/us_board_h6\.json|m2/(?:ea_m2|jp_m2|fx_ecb_month)\.csv|news/gdelt_hourly_crypto_econ\.csv)", re.I)
_UNIT = re.compile(
    rf"logs/training/(?:replay_store|outcome_store)/{_COIN}/[A-Za-z0-9_-]+/"
    rf"(?P<date>20\d\d-\d\d)_\d+_[0-9a-f]{{20}}\.csv\.gz")
_SIGNAL = re.compile(rf"data/decision_features/(?P<date>{_DATE})\.jsonl")
_REPORTS = {"learning/round_summary.json", "learning/research_state.json"}
_PUBLIC_DIRS = (*DATA_FOLDERS, "data/macro", "data/New folder/macro", "data/New folder/fundingRate",
                "data/New folder/metrics", "data/options", "data/onchain", "data/etf", "data/Whale_alert",
                "data/bybit", "data/coinalyze", "data/m2", "data/news")
_NEWS_STREAM = "data/news/_work/files.jsonl"


def _when(value):
    value = str(value).strip()
    if value.isdecimal() and len(value) in (10, 13):
        return int(value) * (1000 if len(value) == 10 else 1)
    if value.isdecimal() and len(value) == 14:
        day = dt.datetime.strptime(value, "%Y%m%d%H%M%S")
    else:
        day = dt.datetime.fromisoformat(value + "-01" if len(value) == 7 else value)
    return int(day.replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def generation_path(name, kind):
    """The same path policy runs on the publisher and each desktop before any file access."""
    try:
        sf.relative(name)
        if kind == "learning":
            unit = _UNIT.fullmatch(name)
            if unit:
                return True
            return name in _REPORTS
        if kind == "features":
            signal = _SIGNAL.fullmatch(name)
            return bool(signal and len(signal["date"]) == 10)
        if kind != "inputs":
            return False
        series = _MARKET.fullmatch(name)
        if series:
            dataset, interval = series["dataset"], series["interval"]
            return (series["label"] == (interval or dataset)
                    and (dataset in ("klines", "premium")) == bool(interval)
                    and (not name.startswith("data/New folder/") or dataset in ("fundingRate", "metrics"))
                    and (series["provisional"] is None or dataset == "fundingRate"))
        return (name in {"data/klines/listings.json", "data/premium/listings.json", _NEWS_STREAM}
                or bool(_PUBLIC_CSV.fullmatch(name)))
    except (ValueError, TypeError, OverflowError):
        return False


def _safe_files(root, folders):
    for folder in folders:
        try:
            directory = sf.beneath(root, folder)
        except ValueError:
            continue
        for parent, directories, files in os.walk(directory):
            here = Path(parent)
            permitted = []
            for name in sorted(directories):
                try:
                    rel = (here / name).relative_to(root).as_posix()
                    sf.beneath(root, rel)
                except ValueError:
                    continue
                permitted.append(name)
            directories[:] = permitted
            yield from ((here / file).relative_to(root).as_posix() for file in sorted(files))


def _public_paths(root, coins):
    for name in _safe_files(root, _PUBLIC_DIRS):
        if not generation_path(name, "inputs"):
            continue
        market = _MARKET.fullmatch(name)
        stem = Path(name).stem.split("_")[0]
        symbol = market["coin"] if market else stem if re.fullmatch(_COIN, stem) else None
        if symbol is None or coins is None or symbol in coins:
            yield name


def _derived(share, payload, mtime_ns=0):
    stamp = hashlib.sha256(payload).hexdigest()
    path = sf.beneath(share, f"generation-data/{stamp}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or sf.sha(path) != stamp:
        if shutil.disk_usage(path.parent).free < len(payload) + sf.SHARE_DISK_RESERVE:
            raise OSError("B344 spool has insufficient free space")
        atomic_write(path, payload)
        if sf.sha(path) != stamp:
            raise ValueError("B344 derived blob has changed")
    return {"size": len(payload), "sha256": stamp, "mtime_ns": mtime_ns, "derived": True}


def _freeze_unit(share, path, record):
    """Keep the exact cache bytes available through a later round's replacements."""
    dest = sf.beneath(share, f"generation-data/{record['sha256']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        try:
            os.link(path, dest)
        except OSError:
            if not dest.is_file():
                # The read-only runtime share can serve the unit on a different volume.
                return {**record, "derived": False}
    sf.verify_file(dest.parent, dest.name, record, mtime=False, cache_hash=True)
    return {**record, "derived": True}


def _public_record(root, share, name, old):
    path = sf.beneath(root, name)
    status = path.stat()
    if (old and (not sf.mutable_source(path) or old.get("filtered") is False)
            and (old.get("source_size", old["size"]), old["mtime_ns"]) == (status.st_size, status.st_mtime_ns)):
        return old
    if not sf.mutable_source(path):
        return {**sf.file_record(path), "derived": False}
    with sf.read_source(path, source_root=root) as stream:
        original = stream.read()
    after = path.stat()
    if (after.st_ino, after.st_mtime_ns, len(original)) != (status.st_ino, status.st_mtime_ns, status.st_size):
        raise ValueError("B344 source changed during read")
    return {**_derived(share, original, status.st_mtime_ns), "source_size": status.st_size, "filtered": False}


def _signal_records(root, share, cutoff):
    """Export only completed five-minute batches of numeric decision-time features."""
    from tools import rule_test as rt

    cursor_path = sf.beneath(share, "generations/signal_cursor.json")
    cursor = sf.get(cursor_path) or {}
    records = cursor.get("files", {})
    pending = {}
    sources = {"live": "logs/live/decisions.jsonl", "demo": "logs/paper_lab/signal_rows.jsonl"}
    for source, rel in sources.items():
        path = sf.beneath(root, rel)
        if not path.is_file():
            continue
        st = path.stat()
        identity = [st.st_dev, st.st_ino]
        prior = cursor.get(source) or {}
        offset = prior.get("offset", 0) if prior.get("identity") == identity else 0
        with sf.open_read(path) as stream:
            offset = offset if 0 <= offset <= st.st_size else 0
            stream.seek(offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                try:
                    row = json.loads(line)
                    logged = int(row["ts_ms"])
                    if logged >= cutoff:
                        break
                    decision = int(row["candle_ms"]) + 60_000 if row.get("candle_ms") else logged
                    inputs, strategy = row.get("inputs"), row.get("strategy")
                    coin = str(row.get("inst_id", "")).removesuffix("-SWAP").replace("-", "").upper()
                    action = row.get("action")
                    if (row.get("event", "signal_row" if source == "demo" else "") == "signal_row"
                            and strategy in rt.STRATEGIES and action in ("LONG", "SHORT")
                            and re.fullmatch(_COIN, coin) and isinstance(inputs, dict)
                            and 0 <= logged - decision <= 300_000):
                        features = {name: inputs[name] for name in rt.assist.FEATURES
                                    if type(inputs.get(name)) in (int, float) and math.isfinite(inputs[name])}
                        if features:
                            day = time.strftime("%Y-%m-%d", time.gmtime(decision / 1000))
                            pending.setdefault(day, set()).add(sf.canonical(
                                {"source": source, "coin": coin, "strategy": strategy, "action": action,
                                 "decision_ms": decision, "features": features}).encode() + b"\n")
                except (ValueError, KeyError, TypeError, OverflowError):
                    pass
                offset = stream.tell()
        cursor[source] = {"identity": identity, "offset": offset}
    for day, rows in pending.items():
        name = f"data/decision_features/{day}.jsonl"
        if not generation_path(name, "features"):
            continue
        previous = records.get(name)
        if previous:
            stamp = sf.version(previous["sha256"])
            path = sf.verify_file(share / "generation-data", stamp, previous, mtime=False)
            rows.update(path.read_bytes().splitlines(keepends=True))
        record = _derived(share, b"".join(sorted(rows)), cutoff * 1_000_000)
        records[name] = previous if previous and previous["sha256"] == record["sha256"] else record
    cursor["files"] = records
    sf.save(cursor_path, cursor)
    return records


def _coverage(files):
    datasets = {}
    for name, record in files.items():
        path = sf.relative(name)
        dataset = path.parts[2 if path.parts[1] == "New folder" else 1]
        item = datasets.setdefault(dataset, {"files": 0, "source_mtime_ns": 0, "through": None})
        item["files"] += 1
        item["source_mtime_ns"] = max(item["source_mtime_ns"], record["mtime_ns"])
        dated = _MARKET.fullmatch(name) or _UNIT.fullmatch(name) or _SIGNAL.fullmatch(name)
        if dated:
            item["through"] = max(item["through"] or "", dated["date"])
    return datasets


def _publish(share, channel, files, round_id=None, learning=None):
    if not files:
        return None
    kind = "inputs" if channel == "round" else channel
    manifest = {"schema": sf.SCHEMA, "kind": kind, "round": round_id, "files": files, "coverage": _coverage(files)}
    if channel == "round":
        manifest["learning"] = learning
    encoded = sf.canonical(manifest).encode("utf-8")
    stamp = hashlib.sha256(encoded).hexdigest()
    head_path = sf.generation_head(share, channel)
    head = sf.get(head_path) or {}
    if stamp != head.get("current"):
        manifest_path = sf.beneath(share, f"generations/{stamp}.json")
        if shutil.disk_usage(share).free < len(encoded) + sf.SHARE_DISK_RESERVE:
            raise OSError("B344 spool has insufficient free space for a manifest")
        sf.atomic_write(manifest_path, encoded.decode("utf-8"))
        sf.save(head_path, {"current": stamp, "previous": head.get("current"), "published_s": time.time()})
    return stamp


def _share(root):
    from tools.worker_farm import controller

    try:   # Input generations go only to an enabled profile's validated share (controller.membership)
        farm = controller.membership(root)
        path = farm["share"] if farm and farm["enabled"] else None
        return path if (path is not None and not any(sf._FORBIDDEN.search(part) for part in path.parts)
                        and path.is_dir()) else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _prune_generations(share):
    now = time.time()
    keep, used = set(), set()
    cursor = sf.get(sf.beneath(share, "generations/signal_cursor.json")) or {}
    used.update(sf.version(record["sha256"]) for record in cursor.get("files", {}).values())
    for channel in sf.MIRROR_CHANNELS:
        head = sf.get(sf.generation_head(share, channel)) or {}
        for stamp in (head.get("current"), head.get("previous")):
            if stamp:
                keep.add(sf.version(stamp))
    learning = set()
    for stamp in keep | set(sf.active_pulls(share, now)):
        try:
            manifest = sf.read_generation(share, stamp)
        except FileNotFoundError:
            if stamp in keep:
                raise
            continue   # a desktop published its pull after this generation had already retired
        keep.add(stamp)
        used.update(rec["sha256"] for rec in manifest["files"].values() if rec["derived"])
        if bound := manifest.get("learning"):
            learning.add(sf.version(bound))
    for stamp in learning - keep:
        used.update(rec["sha256"] for rec in sf.read_generation(share, stamp)["files"].values() if rec["derived"])
        keep.add(stamp)
    for path in (share / "generations").glob("*.json"):
        if sf._DIGEST.fullmatch(path.stem) and path.stem not in keep:
            path.unlink(missing_ok=True)
    for path in (share / "generation-data").iterdir() if (share / "generation-data").is_dir() else ():
        if sf._DIGEST.fullmatch(path.name) and path.name not in used and path.stat().st_mtime < now - sf.PULL_TTL:
            path.unlink(missing_ok=True)


def _input_generation(root, channel, round_id=None, coins=None, now=None):
    root = Path(root)
    share = _share(root)
    if share is None:
        return None
    try:
        with sf.locked(sf.beneath(share, f"generations/{channel}-scan.lock"), attempts=1):
            now = time.time() if now is None else now
            checked = sf.beneath(share, "generations/market_checked.json")
            head = sf.get(sf.generation_head(share, channel)) or {}
            if channel == "round":
                if head.get("current") and sf.read_generation(share, head["current"])["round"] == round_id:
                    return head["current"]
            elif now - (sf.get(checked) or {}).get("at", float("-inf")) < 86400:
                return head.get("current")
            old = {}
            for source in ("inputs", channel) if channel == "round" else ("round", "inputs"):
                previous = sf.get(sf.generation_head(share, source)) or {}
                if previous.get("current"):
                    old.update(sf.read_generation(share, previous["current"])["files"])
            selected = {*coins, "BTCUSDT"} if coins is not None else None
            files = {name: _public_record(root, share, name, old.get(name))
                     for name in _public_paths(root, selected)}
            if not any(name.startswith("data/klines/") and name.endswith(".zip") for name in files):
                return None
            with sf.locked(sf.beneath(share, "generations/publish.lock")):
                learning = (sf.get(sf.generation_head(share, "learning")) or {}).get("current")
                stamp = _publish(share, channel, files, round_id, learning)
                if channel == "inputs":
                    sf.save(checked, {"at": now})
                _prune_generations(share)
            try:
                export_bulk(root, share)
            except (OSError, ValueError, TypeError, KeyError) as error:
                print(f"bulk export deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)
            return stamp
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Worker {channel} sync deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)
        return None


_refresh_process = None


def refresh_input_generation(root, *, now=None, background=True):
    """Run the five-minute feature shipment and daily archive scan in a low-priority process."""
    global _refresh_process
    root = Path(root)
    now = time.time() if now is None else now
    share = _share(root)
    if share is None:
        return None
    if background:
        if _refresh_process is None or _refresh_process.poll() is not None:
            flags = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS if os.name == "nt" else 0
            _refresh_process = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).resolve()), "--refresh", str(root.resolve()), str(now)],
                creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        return None
    try:
        sf.sweep_read_aliases(root)
    except (OSError, ValueError) as error:
        print(f"scratch cleanup deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)
    try:
        with sf.locked(sf.beneath(share, "generations/features-scan.lock"), attempts=1):
            records = _signal_records(root, share, int(now // 300) * 300_000)
            with sf.locked(sf.beneath(share, "generations/publish.lock")):
                _publish(share, "features", records)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"feature sync deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)
    return _input_generation(root, "inputs", now=now)


def seal_input_generation(root, round_id, *, coins=None):
    """After step 1, seal the round coins (including BTC context) and return the exact desktop gate digest."""
    return _input_generation(root, "round", str(round_id), coins)


def publish_learning_generation(root, round_id, summary=None):
    """Publish a projected report and validated replay units consumed by the desktop table builder."""
    root = Path(root)
    share = _share(root)
    if share is None:
        return None
    try:
        with sf.locked(sf.beneath(share, "generations/publish.lock")):
            from tools import entry_search, outcomes, rule_test

            source = summary if isinstance(summary, dict) else {}
            status = source.get("outcome")
            report = {"outcome": status if status in ("winner", "kept", "nothing", "failed") else "finished"}
            for field in ("started_s", "finished_s", "rows", "trades"):
                value = source.get(field)
                if type(value) in (int, float) and math.isfinite(value):
                    report[field] = value
            files = {"learning/round_summary.json": _derived(share, sf.canonical(report).encode())}
            head = sf.get(sf.generation_head(share, "round")) or {}
            cached = {"round_inputs": head.get("current"), "replay_code": rule_test.replay_code(),
                      "outcomes_code": outcomes.ENGINE, "entry_recipe": entry_search.code_fingerprint()}
            train = "logs/training"
            previous = entry_search.read(sf.beneath(root, f"{train}/{entry_search.STATUS}"))
            counts = previous.get("counts") or {}
            cached["screened"] = {name: counts[name] for name in rule_test.STRATEGIES
                                  if type(counts.get(name)) is int and counts[name] >= 0}
            files["learning/research_state.json"] = _derived(share, sf.canonical(cached).encode())
            previous = (sf.get(sf.generation_head(share, "learning")) or {}).get("current")
            old = sf.read_generation(share, previous)["files"] if previous else {}
            for name in _safe_files(root, (f"{train}/{rule_test.rs.HOME}",)):
                if not generation_path(name, "learning"):
                    continue
                path = sf.beneath(root, name)
                status = path.stat()
                record = old.get(name)
                if record and (status.st_size, status.st_mtime_ns) == (record["size"], record["mtime_ns"]):
                    files[name] = record
                    continue
                try:
                    rule_test.rs.read_unit(path)
                except (OSError, EOFError, ValueError, IndexError):
                    continue
                files[name] = _freeze_unit(share, path, sf.file_record(path))
            stamp = _publish(share, "learning", files, str(round_id))
            _prune_generations(share)
            return stamp
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"learning sync deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)
        return None


def _proof(share, role, stamp):
    return sf.beneath(sf.lane(share, role, "outbox"), f"b344-ready-{sf.version(stamp)}.json")


def acknowledged_generation(share, role, release, generation=None, kind="inputs"):
    """Return the digest of a complete generation proved by this desk on the requested release."""
    try:
        if generation is None:
            channels = ("round", "inputs") if kind == "inputs" else (kind,)
            for channel in channels:
                head = sf.get(sf.generation_head(share, channel)) or {}
                for stamp in (head.get("current"), head.get("previous")):
                    if stamp and acknowledged_generation(share, role, release, stamp, kind):
                        return stamp
            return None
        proof = sf.get(_proof(share, role, generation)) or {}
        if (proof.get("worker"), proof.get("release"), proof.get("kind"), proof.get("generation")) == (
                role, release, kind, generation):
            return generation
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


class LocalOnly(ValueError):
    """The job needs an input that stays on this PC."""


def job_mirror_records(share, generation, inputs):
    """Lease inputs under data/ must agree with the sealed safe generation before dispatch."""
    manifest = _lease_generation(Path(share), generation)
    if manifest["kind"] != "inputs":
        raise ValueError("B344 job requires a sealed input generation")
    learned = None
    records = {}
    for item in inputs:
        name = item["path"]
        path = sf.relative(name)
        if name.startswith("logs/training/forest_fits/inputs/"):
            raise LocalOnly("B344 keeps the forest's sample on the POOL_LEAD")
        if name.startswith(("logs/training/replay_store/", "logs/training/outcome_store/")):
            if not generation_path(name, "learning"):
                raise LocalOnly("B344 keeps partial replay and outcome units on the POOL_LEAD")
            if learned is None:
                stamp = manifest.get("learning")
                learned = _lease_generation(Path(share), stamp)["files"] if stamp else {}
            rec = learned.get(name)
            if rec and (rec["size"], rec["mtime_ns"]) == (item["bytes"], item["mtime_ns"]):
                records[name] = {key: rec[key] for key in ("sha256", "size", "mtime_ns")}
            continue
        if path.parts[0] != "data":
            continue
        rec = manifest["files"].get(name)
        if rec and rec.get("filtered", rec["derived"]):
            raise LocalOnly("B344 joined history needs the original series")
        if not rec or (rec["size"], rec["mtime_ns"]) != (item["bytes"], item["mtime_ns"]):
            raise ValueError("B344 job needs market input outside its sealed generation")
        records[name] = {key: rec[key] for key in ("sha256", "size", "mtime_ns")}
    return records


@lru_cache(maxsize=2)
def _lease_generation(share, generation):
    return sf.read_generation(share, generation)


def sync_generations(share, local, role, release, *, source=None, mirror=None):
    """Pull missing content from the read-only source. An offline worker needs only the current heads to catch up."""
    share, local = Path(share), Path(local)
    mirror = Path(mirror) if mirror is not None else local / "mirror"
    source = Path(source) if source is not None else None
    for root in (mirror, source):
        if root is not None and (not root.is_absolute() or any(sf._FORBIDDEN.search(part) for part in root.parts)):
            raise ValueError("B344 requires a safe absolute mirror location")
    if source is not None and (mirror == source or mirror.is_relative_to(source) or source.is_relative_to(mirror)):
        raise ValueError("B344 mirror must be separate from the read-only source")
    vault = sf.beneath(mirror, sf._MIRROR)
    vault.mkdir(parents=True, exist_ok=True)
    out = {}
    with sf.locked(sf.beneath(vault, "sync.lock"), attempts=1):
        for channel in sf.MIRROR_CHANNELS:
            stamp = None
            pin = None
            try:
                head = sf.get(sf.generation_head(share, channel)) or {}
                stamp = head.get("current")
                if not stamp:
                    continue
                kind = "inputs" if channel == "round" else channel
                view = sf.beneath(vault, f"views/{sf.version(stamp)}")
                if not view.is_dir() or not acknowledged_generation(share, role, release, stamp, kind):
                    pin = sf.pulling_path(share, role, channel)
                    last = 0.0

                    def progress():
                        nonlocal last
                        now = time.time()
                        if not last or now - last >= 60:
                            sf.save(pin, {"generation": stamp, "at": now})
                            last = now

                    progress()
                    manifest = sf.read_generation(share, stamp)
                    if manifest["kind"] != kind:
                        raise ValueError("B344 generation is in the wrong channel")
                    try:
                        sf.mirror_generation(share, mirror, source, stamp, manifest, generation_path, progress=progress)
                    except sf.MirrorFull:
                        if channel != "round":
                            raise
                        # Reclaim partial lower-priority downloads. Complete generations stay pinned.
                        sf.prune_mirror(mirror, share, pending=manifest["files"])
                        sf.mirror_generation(share, mirror, source, stamp, manifest, generation_path, progress=progress)
                    previous = sf.get(sf.generation_head(vault, channel)) or {}
                    sf.save(sf.beneath(vault, f"generations/{stamp}.json"), manifest)
                    sf.save(sf.generation_head(vault, channel),
                            {"current": stamp, "previous": previous.get("current")
                             if previous.get("current") != stamp else previous.get("previous")})
                    sf.save(_proof(share, role, stamp), {"schema": sf.SCHEMA, "worker": role, "release": release,
                                                       "kind": kind, "generation": stamp, "at": time.time()})
                    if channel == "features" and stamp != previous.get("current"):
                        retired = previous.get("previous")
                        if retired and retired != stamp:
                            sf.drop_mirror_view(vault, retired)
                proof = sf.get(_proof(share, role, stamp)) or {}
                out[channel] = {"state": "verified", "generation": stamp, "verified_s": proof.get("at")}
            except (OSError, ValueError, TypeError, KeyError) as error:
                out[channel] = {"state": "deferred", "generation": stamp, "reason": sf.short_message(error)}
            finally:
                if pin is not None:
                    pin.unlink(missing_ok=True)
        if out:
            status_path = sf.beneath(sf.lane(share, role, "outbox"), "b344-sync.json")
            previous = sf.get(status_path) or {}
            if previous != out:
                try:
                    if any(previous.get(c) != out.get(c) for c in ("inputs", "round", "learning")):
                        sf.prune_mirror(mirror, share)
                    for proof in status_path.parent.glob("b344-ready-*.json"):
                        stamp = proof.stem.removeprefix("b344-ready-")
                        if sf._DIGEST.fullmatch(stamp) and not sf.beneath(vault, f"views/{stamp}").is_dir():
                            proof.unlink(missing_ok=True)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    out["cleanup"] = {"state": "deferred", "reason": sf.short_message(error)}
                sf.save(status_path, out)
    return out


# The read-only share exposes data by content hash for bulk sync, with HTTPS available when the copy fails.
BULK = "bulk"                  # beside the spool on POOL_LEAD: worker-pool\bulk, the share's only folder
BULK_SHARE = "OKX-Pool-Bulk$"
BULK_CHANNELS = ("inputs", "round")   # data/ files only; learning units (logs/training) stay on the HTTPS path
BULK_LOGIN = "bulk-share-login.json"  # per desktop, in the worker data folder, readable by the worker account only
BULK_MIN = 500                 # a smaller gap goes over Sync's own per-file path
BULK_EVERY = 600               # seconds between bulk looks once nothing was copied
BULK_TIMEOUT = 6 * 3600


def _bulk_files(manifest):
    return {sf.version(rec["sha256"]): (name, rec) for name, rec in manifest["files"].items()
            if name.startswith("data/") and generation_path(name, manifest["kind"])}


def export_bulk(root, share):
    """POOL_LEAD: link the current inputs and round generations' data files into worker-pool\\bulk\\objects\\<sha256>.
    Only paths a generation publishes (the exam-safe data/ policy), never code, state, models or logs. Opt-in: the
    folder exists only once the Installer has set up the share. Returns the number of new links."""
    share = Path(share)
    bulk = share.parent / BULK
    if not bulk.is_dir():
        return None
    objects = bulk / "objects"
    objects.mkdir(exist_ok=True)
    heads, keep, linked = {}, set(), 0
    for channel in BULK_CHANNELS:
        stamp = (sf.get(sf.generation_head(share, channel)) or {}).get("current")
        if not stamp:
            continue
        manifest = sf.read_generation(share, stamp)
        for sha, (name, rec) in _bulk_files(manifest).items():
            keep.add(sha)
            dest = sf.beneath(objects, sf.version(sha))
            if dest.is_file():
                continue
            src = sf.beneath(share, f"generation-data/{sha}") if rec["derived"] else sf.beneath(Path(root), name)
            try:
                st = src.stat()
                if st.st_size == rec["size"] and (rec["derived"] or st.st_mtime_ns == rec["mtime_ns"]):
                    os.link(src, dest)
                    linked += 1
            except OSError:
                continue   # changed since publication or on another volume: Sync's HTTPS path still serves it
        sf.atomic_write(sf.beneath(bulk, f"generations/{sf.version(stamp)}.json"), sf.canonical(manifest))
        heads[channel] = stamp
    sf.save(bulk / "heads.json", heads)
    for path in objects.iterdir():
        if sf._DIGEST.fullmatch(path.name) and path.name not in keep:
            path.unlink(missing_ok=True)   # a link only; the published file itself stays
    for path in (bulk / "generations").glob("*.json"):
        if path.stem not in heads.values():
            path.unlink(missing_ok=True)
    return linked


def _bulk_connect(remote, login):
    """Open the share with the worker's own read-only account (works under an S4U task, unlike saved credentials)."""
    if login is None or os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class NetResource(ctypes.Structure):
        _fields_ = [("dwScope", wintypes.DWORD), ("dwType", wintypes.DWORD), ("dwDisplayType", wintypes.DWORD),
                    ("dwUsage", wintypes.DWORD), ("lpLocalName", wintypes.LPWSTR), ("lpRemoteName", wintypes.LPWSTR),
                    ("lpComment", wintypes.LPWSTR), ("lpProvider", wintypes.LPWSTR)]

    resource = NetResource(dwType=1, lpRemoteName=str(remote))   # RESOURCETYPE_DISK, no drive letter, not persistent
    code = ctypes.WinDLL("mpr").WNetAddConnection2W(ctypes.byref(resource), login["password"], login["user"], 0)
    return code in (0, 1219)   # 1219: this session already holds a connection to that server


def _bulk_disconnect(remote):
    if os.name == "nt":
        import ctypes
        ctypes.WinDLL("mpr").WNetCancelConnection2W(str(remote), 0, True)


def _bulk_manifest(remote, stamp):
    path = Path(remote) / "generations" / f"{sf.version(stamp)}.json"
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("B390 bulk manifest is too large")
    manifest = json.loads(path.read_bytes())
    if (not isinstance(manifest, dict) or sf.digest(manifest) != stamp or manifest.get("schema") != sf.SCHEMA
            or manifest.get("kind") != "inputs" or not isinstance(manifest.get("files"), dict)):
        raise ValueError("B390 bulk manifest does not match its generation")
    return manifest


def _bulk_place(path, dest, rec, *, seed=False):
    """Publish a verified store file at dest by a whole-file rename, never by writing into an existing file. A seed of
    another size (the name's older content) is replaced; anything else that exists is kept."""
    if dest.exists() and not (seed and dest.stat().st_size != rec["size"]):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    draft = dest.with_name(f"write-{uuid.uuid4().hex}")
    try:
        try:
            os.link(path, draft)
        except OSError:   # another volume: a verified copy
            sf.copy_file(path, draft, rec, mtime=False)
        (os.replace if seed else os.rename)(draft, dest)
    except FileExistsError:
        pass   # Sync placed its own copy meanwhile
    finally:
        draft.unlink(missing_ok=True)


def bulk_fill(share, local, mirror, role, *, remotes=None, shutdown=None, popen=subprocess.Popen):
    """Desktop, while Sync is syncing: seed the vault with the files Sync already holds and, when BULK_MIN or more
    are missing, robocopy those from the bulk share into <work>\\bulk, keep each one whose size and SHA-256 match its
    manifest record, and link it into Sync's generation-data and the seed path (mirror\\<name>). Returns the files
    handed over (0: seeds only), None when Sync is not syncing or no share answers."""
    share, local = Path(share), Path(local)
    status = sf.get(sf.lane(share, role, "outbox") / "pool-sync.json") or {}
    if status.get("state") != "syncing":
        return None
    try:
        login = sf.get(local.parent / BULK_LOGIN)
    except (OSError, ValueError):
        login = None
    hosts = sorted(ln.POOL_HOSTS, key=lambda host: not host[:1].isdigit())   # LAN first; Tailscale stays the fallback
    for remote in remotes or [Path(f"\\\\{host}\\{BULK_SHARE}") for host in hosts]:
        connected = _bulk_connect(remote, login)
        try:
            heads = json.loads((Path(remote) / "heads.json").read_bytes())
            break
        except (OSError, ValueError):
            if connected:
                _bulk_disconnect(remote)
    else:
        return None
    try:
        wanted = {}
        for channel in BULK_CHANNELS:
            if heads.get(channel):
                wanted.update(_bulk_files(_bulk_manifest(remote, heads[channel])))
        data, store = share / "generation-data", local / "bulk"
        store.mkdir(exist_ok=True)
        gaps = []
        for sha, (name, rec) in wanted.items():
            if not (data / sha).is_file():
                gaps.append(sha)
                continue
            # Sync verified this file when it fetched it: seed the vault (it links a seed after its own hash
            # check, instead of copying) and keep robocopy from fetching it again.
            _bulk_place(data / sha, store / sha, rec)
            if mirror is not None:
                _bulk_place(data / sha, sf.beneath(Path(mirror), name), rec, seed=True)
        if len(gaps) < BULK_MIN:
            return 0
        # /XC /XN /XO: never overwrite a store file (store files are hard links into generation-data)
        copy = popen(["robocopy", str(Path(remote) / "objects"), str(store), "/MT:16", "/XC", "/XN", "/XO",
                      "/R:2", "/W:5", "/NP", "/NFL", "/NDL", "/NJH", "/NJS"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        began = time.monotonic()
        while copy.poll() is None:
            if (shutdown is not None and shutdown.is_set()) or time.monotonic() - began > BULK_TIMEOUT:
                copy.kill()
                copy.wait()
                break
            time.sleep(1)
    finally:
        if connected:
            _bulk_disconnect(remote)

    def take(sha):
        name, rec = wanted[sha]
        path = store / sha
        try:
            if path.stat().st_size != rec["size"] or sf.sha(path) != sha:
                path.unlink()   # a partial or wrong copy: robocopy fetches it again, or Sync's HTTPS path does
                return 0
            _bulk_place(path, data / sha, rec)
            if mirror is not None:
                _bulk_place(path, sf.beneath(Path(mirror), name), rec, seed=True)
            return 1
        except OSError:
            return 0

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max(1, os.cpu_count() or 1)) as pool:
        taken = sum(pool.map(take, [sha for sha in gaps if (store / sha).is_file()]))
    for path in store.iterdir():
        if path.name not in wanted:
            path.unlink(missing_ok=True)
    return taken


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--refresh":
    refresh_input_generation(Path(sys.argv[2]), now=float(sys.argv[3]), background=False)
if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--export-bulk":   # The Installer's first fill
    print(f"bulk export: {export_bulk(Path(sys.argv[2]), _share(Path(sys.argv[2])))} new links", flush=True)
