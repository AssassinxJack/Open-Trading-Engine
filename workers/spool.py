"""Controller-owned leases and immutable files for the private share."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath

import runlock
from state import REPLACE_TRIES, atomic_write, durable_replace

SCHEMA = 1
TTL = 90
MAX_LEASE = 20 * 60
HEAVY_LEASE = 60 * 60
RENEWALS = 4   # A lease that keeps beating is renewed up to this many times its first length; a silent one ends at TTL
HEAVY_OUTCOME_OUTPUTS = 128   # Full coin bundles with hundreds of outcome files need the bounded heavy lease.
# Keep the heavy lease below the total lease ceiling.
HEAVY_SLOT_SECONDS = (8225 + 2) // 3   # Round up the measured seconds per part per slot.
HEAVY_SLOTS = max(1, RENEWALS * HEAVY_LEASE * 2 // 3 // HEAVY_SLOT_SECONDS)
RECEIPT = "receipt.json"
WORKERS = {"worker_local", "pool_lead", "worker_peer"}
_WORKER_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_RELEASE = re.compile(r"b175-[0-9a-f]{12}-[0-9a-f]{16}")
_FORBIDDEN = re.compile(r"key|secret|token|api|settings", re.I)
# The training files and folders that carry a coin's name, whole and at the end of a path. Only there the coin itself is not
# read for the words above (API3USDT, TOKENUSDT); every other part of the path, and every other name, still is.
_COIN_PATH = re.compile(
    r"(?:^|/)(?:"
    r"(?:klines|premium)/(?P<a>[A-Z0-9]{1,26}USDT)(?:/(?P<bar>1m|4h|1d)(?:/(?P=a)-(?P=bar)-20\d\d-\d\d(?:-\d\d)?\.zip)?)?"
    r"|(?P<set>fundingRate|metrics|bookDepth)/(?P<b>[A-Z0-9]{1,26}USDT)(?:/(?P=b)-(?P=set)-20\d\d-\d\d(?:-\d\d|-provisional)?\.zip)?"
    r"|bybit/(?P<c>[A-Z0-9]{1,26}USDT)_ratio_1d\.csv|coinalyze/(?P<d>[A-Z0-9]{1,26}USDT)_daily\.csv"
    r"|(?:replay_store|outcome_store)/(?P<e>[A-Z0-9]{1,26}USDT)(?:/[A-Za-z0-9_-]+)?"
    r"|(?P<f>[A-Z0-9]{1,26}USDT)/[A-Za-z0-9_-]+/20\d\d-\d\d_\d+_[0-9a-f]{20}\.csv\.gz"
    r"|fit_history/(?P<i>[A-Z0-9]{1,26}USDT)(?:/20\d\d-\d\d_[0-9a-f]{20}\.bin)?"
    r"|replay_parts/[0-9a-z-]+/(?P<g>[A-Z0-9]{1,26}USDT)\.csv\.gz|replay_parity/(?P<h>[A-Z0-9]{1,26}USDT)-\d+\.json)\Z")
# Also CONIN$/CONOUT$ and spaces before the extension ("CON.txt"), as Windows reads them
_DOS = re.compile(r"(con|prn|aux|nul|conin\$|conout\$|com[0-9¹²³]|lpt[0-9¹²³]) *", re.I)
DISK_RESERVE = 2 * 1024**3
SHARE_DISK_RESERVE = 5_000_000_000  # Leave at least 5 GB on the Worker_local
MIRROR_CHANNELS = ("round", "learning", "features", "inputs")
PULL_TTL = 24 * 3600
_MIRROR = ".b344"
_READ_ALIAS = re.compile(r"\.b344-read-(?:(\d{1,20})-)?[0-9a-f]{32}")
POOL_PORT = 4201
POOL_CHUNK = 512 * 1024
POOL_RATE = 8 * 1024**2
POOL_META = 64 * 1024**2
POOL_RESULT_LIMIT = 16 * 1024**3
POOL_LISTENER = "state/worker_pool_listener.json"
_POOL_LEASE = re.compile(r"([0-9a-f]{32})\.json")
_POOL_PREPARE = re.compile(r"([0-9a-f]{64})\.prepare")
_POOL_OUT = re.compile(r"worker\.json|[0-9a-f]{32}\.heartbeat\.json|ready-[0-9a-f]{64}\.json|"
                       r"b344-ready-[0-9a-f]{64}\.json|b344-pulling-(?:round|learning|features|inputs)\.json|"
                       r"b344-sync\.json|pool-sync\.json")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def version(value):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError("Invalid digest")
    return value


def release_version(value):
    if not isinstance(value, str) or not _RELEASE.fullmatch(value):
        raise ValueError("Invalid release ID")
    return value


@lru_cache(maxsize=1)
def _windows_file_functions():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    return create, close, ctypes.c_void_p(-1).value


def open_read(path):
    """A downloader may atomically replace or delete a source while it is being read."""
    if os.name != "nt":
        return Path(path).open("rb")
    import ctypes
    import msvcrt

    create, close, invalid = _windows_file_functions()
    handle = create(os.fspath(io_path(path)), 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x08000000, None)
    if handle == invalid:
        error = ctypes.WinError(ctypes.get_last_error())
        error.filename = os.fspath(path)
        raise error
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        close(handle)
        raise
    return os.fdopen(descriptor, "rb")


def mutable_source(path):
    name = Path(path).name.casefold()
    return name == "listings.json" or name.endswith(("-provisional.zip", ".csv", ".jsonl"))


def _read_aliases(source_root):
    return beneath(real_root(source_root), ".b344-reads")


def sweep_read_aliases(source_root):
    """Release scratch links left behind by a reader that stopped over an hour ago."""
    directory = _read_aliases(source_root)
    if not directory.is_dir():
        return
    before = int(time.time()) - 3600
    last_write = directory.stat().st_mtime
    for path in directory.iterdir():
        match = _READ_ALIAS.fullmatch(path.name)
        # A hard link shares the source's timestamps. Legacy names are safe to age after the directory goes idle.
        if match is None or (int(match[1]) if match[1] else last_write) >= before:
            continue
        try:
            alias = beneath(directory, path.name)
            if alias.is_file():
                alias.unlink(missing_ok=True)
        except (OSError, ValueError):
            continue


@contextmanager
def read_source(path, *, source_root=None):
    """Windows can replace the original name while a reader holds a different NTFS hard link."""
    path = io_path(path)
    if os.name != "nt" or not mutable_source(path):
        with open_read(path) as stream:
            yield stream
        return
    path = path.resolve(strict=True) if not path.drive.startswith("\\\\") else path
    if path.drive.removeprefix("\\\\?\\").upper().startswith(("\\\\", "UNC\\")):
        raise OSError("B344 mutable inputs require a frozen blob on the read-only share")
    directory = _read_aliases(source_root if source_root is not None else path.parent)
    directory.mkdir(exist_ok=True)
    alias = beneath(directory, f".b344-read-{int(time.time())}-{uuid.uuid4().hex}")
    os.link(path, alias)   # Fail before touching a mutable source if a stable alias is unavailable.
    try:
        with open_read(alias) as stream:
            yield stream
    finally:
        alias.unlink(missing_ok=True)


def sha(path):
    with open_read(path) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class UnsafeName(ValueError):
    """This one file may not go to another PC."""


def _forbidden(name):
    if known := _COIN_PATH.search(name):
        coin = next(known[group] for group in "abcdefghi" if known[group])
        name = name[:known.start()] + known[0].replace(coin, "COIN")
    return _FORBIDDEN.search(name)


def relative(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("The spool expects a relative POSIX path")
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or _forbidden(name) or any(
        p in (".", "..") or p.endswith((" ", "."))
        or _DOS.fullmatch(p.split(".")[0]) or re.search(r'[<>:"|?*\x00-\x1f]', p)
        for p in path.parts
    ):
        raise UnsafeName(f"Unsafe filename: {name[:120]}")
    return path


def _round_link(root, part):
    """The bot folder's own top folder behind a round copy's junction (tools/frozen_round.py), or None.
    Only for this job's own copy (its ENV) and only when the link points at exactly <its bot folder>/<part>."""
    from tools import frozen_round

    copy, bot = os.environ.get(frozen_round.ENV), os.environ.get(frozen_round.FROM_ENV)
    if not (copy and bot) or part in frozen_round.CODE_DIRS:
        return None
    try:
        if Path(root).resolve() != Path(copy).resolve():
            return None
        target = Path(root, part).resolve(strict=True)
    except OSError:
        return None
    return target if target == Path(bot).resolve() / part and target.is_dir() else None


def real_root(root):
    """Where root's data really is: the bot folder when root is this job's round copy, else root resolved."""
    from tools import frozen_round

    return Path(os.environ[frozen_round.FROM_ENV]).resolve() if _round_link(root, "state") else Path(root).resolve()


def _is_reparse(path):
    try:
        info = io_path(path).lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def beneath(root, name):
    path = Path(root)
    if _is_reparse(path):
        raise ValueError("Reparse point at file root")
    for i, part in enumerate(relative(name).parts):
        path /= part
        if _is_reparse(path):
            if i == 0 and _round_link(root, part):   # A round copy's state/logs/data junction; deeper links stay refused
                continue
            raise ValueError("Reparse point in file path")
    return path


def names(paths):
    result = sorted(str(relative(p)) for p in paths)
    if len({p.casefold() for p in result}) != len(result):
        raise ValueError("Duplicate filename")
    return result


RESULT_PATH_MAX = 259   # Windows MAX_PATH without the \\?\ prefix, which the frozen desktop launcher uploads with


def windows_path_units(path):
    return len(str(path).encode("utf-16-le", errors="surrogatepass")) // 2


def io_path(path, *, longest=0, extended=False):
    """Use Windows extended syntax for long paths or trees that can contain them."""
    path = Path(path)
    if os.name == "nt":
        absolute = os.path.abspath(path)
        if absolute.startswith("\\\\?\\"):
            return Path(absolute)
        if extended or windows_path_units(absolute) + longest > RESULT_PATH_MAX:
            return Path("\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute)
    return path


def result_alias(name):
    """The short member name of a result file whose desktop path would pass MAX_PATH (the listener maps it back)."""
    return f"long/{hashlib.sha256(relative(name).as_posix().encode()).hexdigest()[:40]}"


def read(path):
    try:
        for attempt in range(REPLACE_TRIES):
            try:
                with path.open(encoding="utf-8") as file:
                    data = file.read(2_000_001)
                break
            except PermissionError as error:
                # A writer's atomic replace (the launcher rewrites pool.json every few seconds) briefly denies
                # access or sharing; wait as durable_replace does, then let the error out.
                if attempt + 1 == REPLACE_TRIES:
                    raise
                time.sleep(0.05 * (attempt + 1))
        if len(data) > 2_000_000:
            raise ValueError("Metadata exceeds its size limit")
        return json.loads(data)
    except (ValueError, RecursionError) as error:
        logging.getLogger(__name__).warning("Cannot read worker metadata %s (%s)", path, type(error).__name__)
        raise


def get(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def ready_bundle(path):
    if zipfile.is_zipfile(path):
        return True
    if path.exists():
        logging.getLogger(__name__).warning("Rebuilding damaged worker bundle %s", path)
    return False


def save(path, value):
    atomic_write(path, canonical(value))


@contextmanager
def locked(path, attempts=8):
    handle = runlock.acquire(path, attempts=attempts)
    if handle is None:
        raise BlockingIOError("Another process holds the lock")
    try:
        yield
    finally:
        runlock.release(handle)


def file_record(path, *, source_root=None):
    path = io_path(path)
    original = path.stat()
    if not stat.S_ISREG(original.st_mode):
        raise ValueError("Input is not a regular file")
    with read_source(path, source_root=source_root) as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"sha256": digest, "size": original.st_size, "mtime_ns": original.st_mtime_ns}
    after = path.stat()
    if (after.st_mtime_ns, after.st_size, after.st_ino) != (original.st_mtime_ns, original.st_size, original.st_ino):
        raise ValueError("Source changed during hash")
    return result


@lru_cache(maxsize=150_000)
def _mirror_hash(path, inode, size, mtime_ns, ctime_ns):
    """Verified immutable content can be reused across generation refreshes in this worker."""
    digest = sha(path)
    after = path.stat()
    if (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (inode, size, mtime_ns, ctime_ns):
        raise ValueError("B344 mirror file changed during verification")
    return digest


def verify_file(root, name, record, *, mtime=True, cache_hash=False):
    return _verify(io_path(beneath(root, name)), record, mtime=mtime, cache_hash=cache_hash)


def _verify(path, record, *, mtime, cache_hash=False):
    info = path.stat()
    if (not stat.S_ISREG(info.st_mode) or info.st_size != record["size"]
            or (mtime and info.st_mtime_ns != record["mtime_ns"])):
        raise ValueError("File does not match its manifest")
    actual = (_mirror_hash(path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
              if cache_hash else sha(path))
    if actual != record["sha256"]:
        raise ValueError("File does not match its manifest")
    return path


def copy_file(source, dest, record, *, mtime=True, source_root=None):
    dest = io_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with read_source(source, source_root=source_root) as incoming, dest.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    if mtime:
        os.utime(dest, ns=(record["mtime_ns"], record["mtime_ns"]))
    if _is_reparse(dest.parent) or _is_reparse(dest):
        raise ValueError("Reparse point in file path")
    _verify(dest, record, mtime=mtime)   # the caller checked the whole name; the last part alone no longer says it is a market file


def publish_directory(draft, dest):
    """Publish a verified directory even if Windows briefly holds it open."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.rename(draft, dest)
            return
        except PermissionError:
            if attempt + 1 == REPLACE_TRIES:
                raise
            time.sleep(0.05 * (attempt + 1))


def snapshot(spool, source_root, sources, records=None, *, mirror_records=None, data_view=None):
    """Publish one data manifest and reusable blobs. Only explicit source paths are copied. records: a per-stage
    cache, so a source shared by many parts (one NPZ for every fold) is hashed and verified once, under one identity."""
    records = {} if records is None else records
    inventory = {}
    for name in names(sources):
        pinned = data_view is not None and name.startswith("data/")
        path = beneath(data_view, name.removeprefix("data/")) if pinned else beneath(source_root, name)
        if pinned and name not in (mirror_records or {}):
            raise ValueError("Pinned producer input has no sealed mirror record")
        stat = io_path(path).stat()
        key = ((path, stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns) if pinned
               else (name, stat.st_size, stat.st_mtime_ns))
        if key not in records:
            records[key] = file_record(path, source_root=source_root)
        inventory[name] = records[key]
    store = spool / "blobs"
    store.mkdir(parents=True, exist_ok=True)
    mirror_records = mirror_records or {}
    if any(inventory.get(name) != rec for name, rec in mirror_records.items()):
        raise ValueError("B344 job source changed after the generation was sealed")
    mirrored = mirror_records.keys()
    unseen = {rec["sha256"]: rec["size"] for name, rec in inventory.items()
              if name not in mirrored and not (store / rec["sha256"]).exists()}
    if shutil.disk_usage(store).free < sum(unseen.values()) + SHARE_DISK_RESERVE:
        raise OSError("Spool has insufficient free space")
    for name, info in inventory.items():
        if name in mirrored:
            continue
        blob = version(info["sha256"])
        if (store / blob).exists():
            if ("blob", blob) not in records:
                verify_file(store, blob, info, mtime=False)
                records[("blob", blob)] = True
            continue
        # A Windows 3.13 private temporary directory would transfer its restricted ACL with the blob.
        # Stage a file directly under the store so the published file inherits the lane readers' ACL.
        staged = store / f"write-{uuid.uuid4().hex}"
        try:
            source = beneath(source_root, name)
            copy_file(source, staged, info, mtime=False, source_root=source_root)
            if io_path(beneath(source_root, name)).stat().st_mtime_ns != info["mtime_ns"]:
                raise ValueError("Source changed during copy")
            durable_replace(staged, store / blob)
        finally:
            staged.unlink(missing_ok=True)
    stamp = digest(inventory)
    save(spool / "snapshots" / f"{stamp}.json", inventory)
    return stamp


def materialize(spool, local, stamp, *, mirror=None):
    """Fetch each blob once per worker. Recreate exact ns timestamps in the local snapshot."""
    stamp = version(stamp)
    inventory = read(spool / "snapshots" / f"{stamp}.json")
    if digest(inventory) != stamp:
        raise ValueError("Input manifest does not match the lease")
    result = local / "snapshots" / stamp
    result.parent.mkdir(parents=True, exist_ok=True)
    if result.exists():
        for name in names(inventory):
            verify_file(result, name, inventory[name])
        return result
    blobs = local / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    mirror_blobs = beneath(mirror if mirror is not None else local / "mirror", f"{_MIRROR}/blobs")
    links = {}
    for name in names(inventory):
        rec = inventory[name]
        try:
            candidate = verify_file(mirror_blobs, version(rec["sha256"]), rec, mtime=False, cache_hash=True)
            if candidate.stat().st_mtime_ns == rec["mtime_ns"] and candidate.stat().st_dev == local.stat().st_dev:
                links[name] = candidate
        except (OSError, ValueError):
            continue
    unseen = {version(rec["sha256"]): rec["size"] for rec in inventory.values()
              if not (blobs / version(rec["sha256"])).exists()
              and not (mirror_blobs / version(rec["sha256"])).is_file()}
    if shutil.disk_usage(local).free < sum(rec["size"] for name, rec in inventory.items() if name not in links) + sum(unseen.values()) + DISK_RESERVE:
        raise OSError("Worker has insufficient free space")
    with tempfile.TemporaryDirectory(prefix="stage-", dir=result.parent) as tmp:
        view = Path(tmp) / "data"
        view.mkdir()
        for name in names(inventory):
            info = inventory[name]
            blob = version(info["sha256"])
            cached = blobs / blob
            dest = io_path(beneath(view, name))
            if name in links:
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(links[name], dest)
                    continue
                except OSError:
                    pass  # unsupported hard links or a blob retired since the check
            mirror_copy = mirror_blobs / blob
            if mirror_copy.is_file():
                if shutil.disk_usage(local).free < info["size"] + DISK_RESERVE:
                    raise OSError("Worker has insufficient free space")
                copy_file(beneath(mirror_blobs, blob), dest, info)
                continue
            if not cached.exists():
                copied = Path(tmp) / blob
                source = beneath(spool, f"generation-data/{blob}")
                if not source.is_file():
                    source = beneath(spool / "blobs", blob)
                copy_file(source, copied, info, mtime=False)
                durable_replace(copied, cached)
            copy_file(beneath(blobs, blob), dest, info)
        publish_directory(view, result)
    return result


def generation_head(root, channel):
    if channel not in MIRROR_CHANNELS:
        raise ValueError("Unknown B344 generation channel")
    return beneath(root, f"generations/{channel}.json")


def pulling_path(spool, role, channel):
    if channel not in MIRROR_CHANNELS:
        raise ValueError("Unknown B344 generation channel")
    return beneath(lane(spool, role, "outbox"), f"b344-pulling-{channel}.json")


def active_pulls(spool, now):
    for folder in (spool / "lanes").glob("*"):
        role = folder.name
        for channel in MIRROR_CHANNELS:
            try:
                status = get(pulling_path(spool, role, channel)) or {}
                if -300 <= now - status["at"] < PULL_TTL:
                    yield version(status["generation"])
            except (OSError, KeyError, TypeError, ValueError):
                continue


def read_generation(spool, stamp):
    path = beneath(spool, f"generations/{version(stamp)}.json")
    # Metrics are partitioned by symbol and day, so full market inventories exceed lease metadata limits.
    import io
    with io.TextIOWrapper(open_read(path), encoding="utf-8") as file:
        data = file.read(64 * 1024**2 + 1)
    if len(data) > 64 * 1024**2:
        raise ValueError("B344 generation manifest is too large")
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or digest(manifest) != stamp or manifest.get("schema") != SCHEMA:
        raise ValueError("B344 manifest does not match its generation")
    return manifest


class MirrorFull(OSError):
    """The reserved free disk space would be breached by the next mirror file."""


def drop_mirror_view(vault, stamp):
    view = beneath(vault, f"views/{version(stamp)}")
    if view.is_dir():
        shutil.rmtree(view)
    beneath(vault, f"generations/{stamp}.json").unlink(missing_ok=True)


def mirror_generation(spool, root, source, stamp, manifest, allow, *, progress=lambda: None):
    """Verify a whole generation locally. A pre-existing file is reusable by content hash."""
    inventory = manifest["files"]
    paths = names(inventory)
    if not all(allow(name, manifest["kind"]) for name in paths):
        raise ValueError("B344 refused a path outside the generation allowlist")
    for record in inventory.values():
        if (set(record) - {"size", "mtime_ns", "sha256", "derived", "source_size", "filtered"}
                or type(record.get("size")) is not int or record["size"] < 0
                or type(record.get("mtime_ns")) is not int or type(record.get("derived")) is not bool
                or type(record.get("filtered", False)) is not bool
                or type(record.get("source_size", record["size"])) is not int):
            raise ValueError("B344 invalid file record")
        version(record["sha256"])
    root = Path(root)
    vault = beneath(root, _MIRROR)
    blobs, view = vault / "blobs", vault / "views" / version(stamp)
    blobs.mkdir(parents=True, exist_ok=True)
    view.parent.mkdir(parents=True, exist_ok=True)
    hashed = _Hashed(vault)
    try:
        return _mirror_view(spool, root, source, stamp, inventory, paths, vault, blobs, view, hashed, progress)
    finally:
        hashed.flush()


def _mirror_view(spool, root, source, stamp, inventory, paths, vault, blobs, view, hashed, progress):
    if view.is_dir():
        try:
            for name in paths:
                progress()
                if not hashed.unchanged(beneath(view, name), inventory[name]):
                    verify_file(view, name, inventory[name], mtime=False)
                    hashed.note(beneath(view, name), inventory[name])
            return view
        except (OSError, ValueError):
            shutil.rmtree(beneath(vault, f"views/{stamp}"))
    with tempfile.TemporaryDirectory(prefix="stage-", dir=view.parent) as tmp:
        draft = Path(tmp) / "view"
        draft.mkdir()
        for name in paths:
            progress()
            record = inventory[name]
            blob = beneath(blobs, record["sha256"])
            if blob.exists() and not hashed.unchanged(blob, record):
                try:
                    verify_file(blobs, blob.name, record, mtime=False, cache_hash=True)
                    hashed.note(blob, record)
                except ValueError:
                    blob.unlink()
            if not blob.exists():
                seed = beneath(root, name)
                if seed.is_file() and seed.stat().st_size == record["size"] and sha(seed) == blob.name:
                    # Preserve the pre-existing desktop copy and use its bytes without downloading them.
                    try:
                        os.link(seed, blob)
                    except OSError:
                        if shutil.disk_usage(blobs).free < record["size"] + DISK_RESERVE:
                            raise MirrorFull("B344 mirror has insufficient free space")
                        temporary = Path(tmp) / blob.name
                        copy_file(seed, temporary, record, source_root=root)
                        durable_replace(temporary, blob)
                else:
                    if shutil.disk_usage(blobs).free < record["size"] + DISK_RESERVE:
                        raise MirrorFull("B344 mirror has insufficient free space")
                    staged = beneath(spool, f"generation-data/{blob.name}")
                    incoming = (staged if record["derived"] or staged.is_file() else
                                beneath(source, name) if source is not None else None)
                    if incoming is None:
                        raise FileNotFoundError("B344 read-only mirror source is unavailable")
                    temporary = Path(tmp) / blob.name
                    copy_file(incoming, temporary, record)
                    durable_replace(temporary, blob)
                hashed.note(blob, record)   # its bytes were just hashed (seed, or the verified copy)
            dest = beneath(draft, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(blob, dest)
        publish_directory(draft, view)
    return view


def _signature(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]


HASHED = "hashed.jsonl"        # In the vault, one [sha256, size, mtime, file id, creation time] line per hash check
HASHED_FLUSH = 1000            # lines; an interrupted pass loses at most this many checks
HASHED_MAX = 256 * 1024**2     # a larger journal is ignored (and rewritten): every file is hashed again


class _Hashed:
    """The stat of each vault file at its last full hash check. A file whose size, times and file id are unchanged
    (a view file is a hard link of its blob, so both match) is not hashed again, also after a restart or a new release,
    and an interrupted pass resumes from its last flush. Append-only, so its size never meets spool.read's 2 MB guard.
    shortcut: an in-place rewrite that also restores size and both times is not seen; that needs write access to the
    worker's own folder."""

    def __init__(self, vault):
        self.path, self.blobs, self.known, self.pending, self.lines = vault / HASHED, vault / "blobs", {}, [], 0
        try:
            if self.path.stat().st_size <= HASHED_MAX:
                with open_read(self.path) as stream:
                    for line in stream:
                        try:
                            sha, *signature = json.loads(line)
                            self.known[version(sha)] = signature
                            self.lines += 1
                        except (ValueError, TypeError):
                            continue   # a torn last line after a kill
        except OSError:
            pass

    def unchanged(self, path, record):
        try:
            return self.known.get(record["sha256"]) == _signature(path)
        except OSError:
            return False

    def note(self, path, record):
        try:
            signature = _signature(path)
        except OSError:
            return   # e.g. beyond MAX_PATH: hashed again next time, as before
        self.known[record["sha256"]] = signature
        self.pending.append(json.dumps([record["sha256"], *signature]) + "\n")
        if len(self.pending) >= HASHED_FLUSH:
            self.flush()

    def flush(self):
        try:
            if self.lines + len(self.pending) > 2 * len(self.known) + HASHED_FLUSH:   # compact to one line per blob
                alive = set(os.listdir(self.blobs)) if self.blobs.is_dir() else set()
                self.known = {sha: sig for sha, sig in self.known.items() if sha in alive}
                atomic_write(self.path, "".join(json.dumps([sha, *sig]) + "\n" for sha, sig in self.known.items()))
                self.lines = len(self.known)
            elif self.pending:
                with self.path.open("a", encoding="utf-8") as file:
                    file.write("".join(self.pending))
                self.lines += len(self.pending)
        except OSError:
            pass   # the journal only saves time; a proof never depends on it
        self.pending = []


def prune_mirror(root, spool, *, pending=None):
    """Keep local complete views and blobs referenced by current or previous published generations."""
    vault = beneath(root, _MIRROR)
    keep = set()
    used = {version(record["sha256"]) for record in (pending or {}).values()}
    for channel in MIRROR_CHANNELS:
        for home in ((vault, spool) if pending is None else (vault,)):
            head = get(generation_head(home, channel)) or {}
            for stamp in (head.get("current"), head.get("previous")):
                if stamp:
                    keep.add(version(stamp))
                    files = read_generation(home, stamp)["files"]
                    used.update(version(v["sha256"]) for v in files.values())
    if pending is None:
        for stamp in set(active_pulls(spool, time.time())) - keep:
            try:
                used.update(version(v["sha256"]) for v in read_generation(spool, stamp)["files"].values())
                keep.add(stamp)
            except FileNotFoundError:
                continue
    for view in (vault / "views").iterdir() if (vault / "views").is_dir() else ():
        if _DIGEST.fullmatch(view.name) and view.name not in keep:
            shutil.rmtree(beneath(vault, f"views/{view.name}"))
    for blob in (vault / "blobs").iterdir() if (vault / "blobs").is_dir() else ():
        if _DIGEST.fullmatch(blob.name) and blob.name not in used:
            blob.unlink(missing_ok=True)
    for path in (vault / "generations").glob("*.json"):
        if _DIGEST.fullmatch(path.stem) and path.stem not in keep:
            path.unlink(missing_ok=True)
    shutil.rmtree(vault / "signatures", ignore_errors=True)   # pin A/E's per-view files, replaced by the hash journal


def spec(release, kind, payload, inputs, outputs):
    return {"schema": SCHEMA, "release": release_version(release), "kind": kind, "payload": payload,
            "config_digest": digest(payload), "inputs": version(inputs), "outputs": names(outputs)}


def lane(spool, worker, direction):
    if not worker_name(worker) or direction not in ("inbox", "outbox"):
        raise ValueError("Unknown lane")
    return beneath(spool, f"lanes/{worker}/{direction}")


def worker_name(name):
    return (isinstance(name, str) and _WORKER_NAME.fullmatch(name) is not None
            and not _FORBIDDEN.search(name) and not _DOS.fullmatch(name))


def pool_inbox(spool, role):
    inbox = lane(spool, role, "inbox")
    entries = {}
    if not inbox.is_dir():
        return entries
    for path in inbox.iterdir():
        if not (_POOL_LEASE.fullmatch(path.name) or _POOL_PREPARE.fullmatch(path.name)):
            continue
        entry = get(path)
        if not entry:
            continue
        if _POOL_LEASE.fullmatch(path.name):
            current = get(lease_record(spool, entry))
            if not current or not identical(entry, current) or current["expires"] <= 0:
                continue
            if beneath(spool, f"accepted/{entry['job']}").is_dir():
                continue
        entries[path.name] = entry
    return entries


def receive_pool_events(spool, device, events, now):
    role = device["lane"]
    out = lane(spool, role, "outbox")
    if not isinstance(events, dict) or len(events) > 1024:
        raise ValueError("Invalid worker event batch")
    for name, value in events.items():
        if (not isinstance(name, str) or not _POOL_OUT.fullmatch(name) or not isinstance(value, dict)
                or value.get("worker", role) != role):
            continue
        if name == "worker.json":
            value = {**value, "at": now, "worker": role, "hostname": device["host"]}
        elif name.endswith(".heartbeat.json"):
            lease = get(lane(spool, role, "inbox") / (name[:32] + ".json"))
            if not lease or not identical(lease, value):
                continue
            last = get(beneath(out, name)) or {}
            sequence = value.get("sequence")
            if type(sequence) is not int or sequence <= last.get("sequence", -1):
                continue
            value = {**value, "seen_s": now}
        target = beneath(out, name)
        try:
            save(target, value)
        except (TypeError, ValueError, RecursionError):
            # A decoded item can still fail canonical JSON serialization.
            continue


def receive_pool_result(spool, role, attempt, source, check):
    """Verify a bounded result bundle and publish it only while the same lane owns the lease."""
    lease_path = lane(spool, role, "inbox") / f"{attempt}.json"
    lease = read(lease_path)
    if lease["attempt"] != attempt or lease["worker"] != role:
        raise PermissionError("Lease belongs to another lane")
    # Keep the whole temporary tree in extended syntax, including TemporaryDirectory's cleanup.
    dest = io_path(output_path(spool, lease), extended=True)
    with zipfile.ZipFile(source) as bundle, tempfile.TemporaryDirectory(prefix="pool-", dir=dest.parent) as tmp:
        entries = bundle.infolist()
        if len(entries) != len({entry.filename for entry in entries}):
            raise ValueError("Duplicate worker result member")
        receipt_info = bundle.getinfo(RECEIPT)
        if receipt_info.file_size > 2 * 1024**2:
            raise ValueError("Worker result receipt is too large")
        receipt = json.loads(bundle.read(receipt_info))
        request = lease["request"]
        if not identical(lease, receipt):
            raise ValueError("Worker result does not match the lease")
        members = {} if receipt.get("state") == "failed" else receipt["files"]
        aliases = receipt.pop("aliases", None) or {}
        if (not isinstance(aliases, dict) or not set(aliases) <= set(members)
                or any(not isinstance(real, str) or alias != result_alias(real) for alias, real in aliases.items())):
            raise ValueError("Worker result names an invalid short alias")
        files = {aliases.get(name, name): record for name, record in members.items()}   # Back to the real names
        member_of = {aliases.get(name, name): name for name in members}
        if receipt.get("state") != "failed" and (receipt.get("state") != "done" or len(files) != len(members)
                or names(files) != request["outputs"] or receipt.get("inputs") != request["inputs"]
                or receipt.get("release") != request["release"]):
            raise ValueError("Worker result does not match the requested outputs")
        if set(bundle.namelist()) != {RECEIPT, *(f"files/{name}" for name in members)}:
            raise ValueError("Unexpected worker result file")
        size = sum(bundle.getinfo(f"files/{name}").file_size for name in members)
        if size > POOL_RESULT_LIMIT or shutil.disk_usage(dest.parent).free < size + SHARE_DISK_RESERVE:
            raise ValueError("Insufficient space for worker result")
        if receipt.get("state") != "failed":
            receipt["files"] = files
        draft = Path(tmp) / "result"
        for name, record in files.items():
            member = bundle.getinfo(f"files/{member_of[name]}")
            if member.file_size != record["size"]:
                raise ValueError("Worker result size differs from receipt")
            output = beneath(draft / "files", name)
            output.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as stream, output.open("xb") as file:
                shutil.copyfileobj(stream, file, POOL_CHUNK)
                file.flush()
                os.fsync(file.fileno())
            verify_file(draft / "files", name, record, mtime=False)
        save(draft / RECEIPT, receipt)
        with check():
            active = get(lease_path)
            if not active or not identical(lease, active):
                raise PermissionError("Lease was withdrawn during the upload")
            if not dest.exists():
                publish_directory(draft, dest)
    return lease


@lru_cache(maxsize=16)
def pool_generation_files(spool, stamp):
    from tools.worker_farm import trigger

    manifest = read_generation(spool, stamp)
    return {record["sha256"]: (name, record) for name, record in manifest["files"].items()
            if not record["derived"] and trigger.generation_path(name, manifest["kind"])}


def pool_input(spool, root, stamp):
    for folder in ("generation-data", "blobs"):
        path = beneath(spool, f"{folder}/{stamp}")
        if path.is_file():
            return path
    for channel in MIRROR_CHANNELS:
        head = get(generation_head(spool, channel)) or {}
        for generation in (head.get("current"), head.get("previous")):
            if generation and (record := pool_generation_files(spool, generation).get(stamp)):
                return verify_file(root, *record, cache_hash=True)
    raise FileNotFoundError("Published input is unavailable")


def make_pool_server(root, certificate, private, *, bind="0.0.0.0", port=POOL_PORT, allowed_sources=(),
                     enrollment_only=False):
    """The pool listener has its own TLS boundary. It exposes no dashboard or bot routes."""
    import ssl
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from ipaddress import ip_address, ip_network

    from tools.worker_farm import controller
    from tools.worker_farm import release

    desk = Path(root)
    root = controller.staged_enrollment(desk) if enrollment_only else desk
    if root is None:
        raise ValueError("Prepare the isolated POOL_LEAD enrollment profile before starting the listener")
    networks = tuple(ip_network(value, strict=False) for value in allowed_sources)
    initial = controller.membership(root)
    if not initial or initial["schema"] != controller.POOL_SCHEMA:
        raise ValueError("Configure the local B363 coordinator before starting the listener")
    serial = threading.Lock()
    trust, contexts = None, None
    checked_release = None

    def tls():
        nonlocal trust, contexts
        state = controller.pool_state(root, {} if enrollment_only else None)
        approved = tuple(item["certificate"] for item in state["devices"].values() if item["status"] == "approved")
        with serial:
            if trust != approved:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                context.load_cert_chain(certificate, private)
                context.verify_mode = ssl.CERT_OPTIONAL
                context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
                if approved:
                    context.load_verify_locations(cadata="\n".join(approved))
                contexts, trust = context, approved
            return contexts

    def release_index(path):
        nonlocal checked_release
        # A release is immutable. A new approved directory is verified before any bytes are offered.
        with serial:
            if not checked_release or checked_release[0] != path:
                manifest = release.verify(path)
                checked_release = (path, manifest, {entry["sha256"]: name for name, entry in manifest["files"].items()})
            return checked_release[1:]

    class PoolHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            data = canonical(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def body_size(self, cap):
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= length <= cap or self.headers.get("Transfer-Encoding"):
                raise ValueError("Invalid request size")
            return length

        def json_body(self, cap):
            return json.loads(self.rfile.read(self.body_size(cap)))

        def send_file(self, path, *, paced=False):
            with open_read(path) as source:
                self.send_response(200)
                self.send_header("Content-Length", str(os.fstat(source.fileno()).st_size))
                self.end_headers()
                began, sent = time.monotonic(), 0
                while data := source.read(POOL_CHUNK):
                    if not controller.pool_device(root, self.fingerprint):
                        return
                    self.wfile.write(data)
                    if paced:
                        sent += len(data)
                        time.sleep(max(0, sent / POOL_RATE - (time.monotonic() - began)))

        @contextmanager
        def check(self):
            with controller.guard(root):
                if not controller.pool_device(root, self.fingerprint):
                    raise PermissionError("Worker approval is required")
                yield

        def route(self, method):
            try:
                joining = method == "POST" and self.path == "/join"
                confirming = method == "GET" and self.path == "/identity"
                discovering = method == "GET" and self.path == "/mode"
                ready = method == "GET" and self.path == "/worker-ready"
                expected = self.headers.get("X-OKX-Pool-Mode")
                if discovering or expected or ready:
                    farm = controller.membership(root)
                    if not farm or farm["schema"] != controller.POOL_SCHEMA:
                        return self.reply(409, {"message": "Pool profile is unavailable"})
                    if enrollment_only:
                        if farm["enabled"] or controller.staged_enrollment(desk) != root:
                            return self.reply(409, {"message": "Enrollment profile is unavailable"})
                        mode = "enrollment"
                    else:
                        mode = "operating" if farm["enabled"] else "paused"
                    if discovering:
                        return self.reply(200, {"mode": mode})
                    if expected and expected != mode:
                        return self.reply(409, {"message": "The coordinator mode changed"})
                if enrollment_only and not (joining or confirming):
                    return self.reply(403, {"message": "Work and transfers are paused while pairing"})
                if joining:
                    body = self.json_body(16 * 1024)
                    if not isinstance(body, dict):
                        raise ValueError("Invalid enrolment request")
                    return self.reply(200, controller.pool_enroll(
                        desk, *(body.get(name) for name in ("certificate", "name", "host", "cores", "ram_gb")),
                        enrollment_only=enrollment_only))
                certificate = self.connection.getpeercert(binary_form=True)
                self.fingerprint = hashlib.sha256(certificate).hexdigest() if certificate else ""
                if enrollment_only:
                    if not controller.pool_device(root, self.fingerprint, {}):
                        raise PermissionError("Worker approval is required")
                    return self.reply(200, controller.pool_confirm(desk, self.fingerprint))
                device = controller.pool_device(root, self.fingerprint)
                if not device:
                    return self.reply(401, {"message": "Worker approval is required"})
                if ready:
                    status = "ready" if mode == "operating" and device["mode"] == "ready" else "paused"
                    return self.reply(200, {"status": status, "fingerprint": self.fingerprint})
                farm = controller.membership(root)
                if not farm or farm["schema"] != controller.POOL_SCHEMA:
                    # Never 409 to a PUT; an older desktop launcher marks a 409'd result uploaded, then deletes it.
                    return self.reply(503 if method == "PUT" else 409, {"message": "Pool profile is unavailable"})
                share, role = farm["share"], device["lane"]
                category, _, name = self.path.removeprefix("/").partition("/")
                if method == "GET" and self.path == "/lane":
                    try:
                        manifest, _ = release_index(farm["release"])
                        release_id, release_error = manifest["release_id"], None
                    except (OSError, ValueError, RuntimeError) as error:
                        release_id, release_error = None, f"Coordinator release refused ({type(error).__name__})"
                    return self.reply(200, {"lane": role, "mode": device["mode"], "power": device["power"],
                                            "sync_revision": device["sync_revision"], "entries": {name: ({**entry, "result_aliases": 1} if _POOL_LEASE.fullmatch(name) else entry)
                                                        for name, entry in pool_inbox(share, role).items()},
                                            "release": release_id, "release_error": release_error,
                                            "generations": {channel: get(generation_head(share, channel)) or {}
                                                            for channel in MIRROR_CHANNELS}})
                if method == "GET" and self.path == "/manifest":
                    return self.reply(200, release_index(farm["release"])[0])
                if method == "GET" and category in ("input", "snapshot", "generation", "release"):
                    stamp = version(name)
                    if category == "release":
                        _, members = release_index(farm["release"])
                        return self.send_file(beneath(farm["release"], members[stamp]))
                    if category == "snapshot":
                        return self.send_file(beneath(share, f"snapshots/{stamp}.json"))
                    if category == "generation":
                        return self.send_file(beneath(share, f"generations/{stamp}.json"))
                    return self.send_file(pool_input(share, root, stamp), paced=True)
                if method == "POST" and self.path == "/events":
                    events = self.json_body(2 * 1024**2)
                    with self.check():
                        receive_pool_events(share, device, events, time.time())
                    return self.reply(200, {})
                if method == "PUT" and category == "result" and _POOL_LEASE.fullmatch(name + ".json"):
                    if not (lane(share, role, "inbox") / f"{name}.json").is_file():
                        return self.reply(410, {"message": "Lease is no longer active"})   # Not 409, see above
                    length = self.body_size(POOL_RESULT_LIMIT)
                    out = lane(share, role, "outbox")
                    out.mkdir(parents=True, exist_ok=True)
                    if shutil.disk_usage(out).free < length + SHARE_DISK_RESERVE:
                        return self.reply(507, {"message": "Insufficient result space"})
                    progress_path = beneath(out, "pool-result.json")
                    transfer = {"attempt": name, "bytes_total": length, "bytes_received": 0}

                    def progress(state, **fields):
                        save(progress_path, {**transfer, **fields, "state": state, "updated_s": time.time()})

                    with tempfile.TemporaryFile(dir=out) as upload:
                        progress("uploading")
                        reported = time.monotonic()
                        try:
                            while length:
                                data = self.rfile.read(min(length, POOL_CHUNK))
                                if not data or not controller.pool_device(root, self.fingerprint):
                                    raise PermissionError("Upload interrupted")
                                upload.write(data)
                                length -= len(data)
                                transfer["bytes_received"] += len(data)
                                if time.monotonic() - reported >= 2:
                                    progress("uploading")
                                    reported = time.monotonic()
                            upload.seek(0)
                            lease = receive_pool_result(share, role, name, upload, self.check)
                        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile):
                            progress("interrupted")
                            raise
                        progress("returned", job=lease["job"], returned_s=time.time())
                    return self.reply(200, {})
                return self.reply(404, {"message": "Unknown pool request"})
            except PermissionError:
                return self.reply(401, {"message": "Worker approval or an active lease is required"})
            except FileNotFoundError:
                return self.reply(404, {"message": "Published file is unavailable"})
            except (KeyError, ValueError, TypeError, zipfile.BadZipFile):
                return self.reply(400, {"message": "Invalid pool request"})
            except (OSError, RuntimeError):
                return self.reply(503, {"message": "Pool data is temporarily unavailable"})

        def do_GET(self):  # noqa: N802
            self.route("GET")

        def do_POST(self):  # noqa: N802
            self.route("POST")

        def do_PUT(self):  # noqa: N802
            self.route("PUT")

    class PoolServer(ThreadingHTTPServer):
        daemon_threads = True
        last_tick = 0

        def verify_request(self, request, address):
            return not networks or any(ip_address(address[0]) in network for network in networks)

        def service_actions(self):
            now = time.time()
            if now - self.last_tick >= 10:
                try:
                    status = {"last_contact_s": now, "port": self.server_port}
                    if enrollment_only:
                        status["enrollment_only"] = True
                    save(beneath(root, POOL_LISTENER), status)
                except OSError:
                    pass
                self.last_tick = now

        def process_request_thread(self, request, address):
            try:
                request.settimeout(8)
                encrypted = tls().wrap_socket(request, server_side=True)
            except (OSError, ValueError):
                self.close_request(request)
                return
            super().process_request_thread(encrypted, address)

    tls()
    return PoolServer((bind, port), PoolHandler)


def identical(lease, message):
    return all(message.get(k) == lease[k] for k in ("job", "attempt", "worker"))


def lease_record(spool, lease):
    job = version(lease["job"])
    return beneath(spool, f"control/{job}{'-replica' if lease.get('replica') is True else ''}.json")


def heartbeat_path(spool, lease):
    return beneath(lane(spool, lease["worker"], "outbox"), f"{lease['attempt']}.heartbeat.json")


def lease_started(spool, lease):
    """The controller or worker recorded a heartbeat for this exact attempt."""
    for path in (lease_record(spool, lease), heartbeat_path(spool, lease)):
        try:
            record = get(path) or {}
        except (OSError, ValueError):
            continue
        if (isinstance(record, dict) and identical(lease, record)
                and type(record.get("sequence")) is int and record["sequence"] >= 0):
            return True
    return False


def heavy_request(request):
    kind, payload = request["kind"], request["payload"]
    return (kind in ("forest_fit", "optuna_tune", "replay")
            or (kind == "outcomes" and len(request["outputs"]) >= HEAVY_OUTCOME_OUTPUTS)
            or (kind == "booster_fit" and payload.get("challenger") in ("cat", "xgb"))
            or (kind == "walk_forward_fold" and payload.get("model_kind", "lightgbm") != "lightgbm"))


def output_path(spool, lease):
    return beneath(lane(spool, lease["worker"], "outbox"), f"{lease['attempt']}.done")


def failure_info(error):
    return {"exception": type(error).__name__, "winerror": getattr(error, "winerror", None)}


def short_message(error_or_text):
    """One line of printable ASCII, at most 160 characters, for receipts and logs."""
    text = str(error_or_text) if not isinstance(error_or_text, str) else error_or_text
    return re.sub(r"[^\x20-\x7e]+", " ", text).strip()[:160]


class WorkerFailed(ValueError):
    def __init__(self, receipt):
        super().__init__("Worker reported failure")
        failure = receipt.get("failure")
        self.failure = None
        if isinstance(failure, dict):
            name, number = failure.get("exception"), failure.get("winerror")
            if isinstance(name, str) and re.fullmatch(r"[a-zA-Z_]\w{0,79}", name, re.ASCII):
                self.failure = {"exception": name, "winerror": number if type(number) is int else None}
                if isinstance(failure.get("message"), str):   # The desktop's own words, kept short
                    self.failure["message"] = short_message(failure["message"])


def prune(spool, keep_since, now):
    """Drop snapshot manifests and blobs only finished rounds used. Kept: every manifest made since keep_since
    (the previous round's start) and every one a pending or active lease or a.prepare request names, and every blob
    one of those lists. A blob written since keep_since is never dropped. Also the accepted results and the desktops' uploads
    (outbox/<attempt>.done) from before keep_since, except those of a pending or active lease."""
    spool, keep, live = Path(spool), set(), set()
    snapshots, blobs = spool / "snapshots", spool / "blobs"
    for path in snapshots.glob("*.json"):
        if path.stat().st_mtime >= keep_since:
            keep.add(path.stem)
    for path in [*(spool / "control").glob("*.json"), *spool.glob("lanes/*/inbox/*.json")]:
        lease = get(path) or {}
        if path.parent.name == "inbox" or lease.get("expires", 0) > now:
            keep.add((lease.get("request") or {}).get("inputs"))
            live |= {lease.get("job"), lease.get("attempt")}
    keep |= {path.name.removesuffix(".prepare") for path in spool.glob("lanes/*/inbox/*.prepare")}
    used = {record["sha256"] for stamp in keep if isinstance(stamp, str) and re.fullmatch(r"[0-9a-f]{64}", stamp)
            for record in (get(snapshots / f"{stamp}.json") or {}).values()}
    dropped = freed = 0
    for path in snapshots.glob("*.json"):
        if path.stem not in keep:
            path.unlink(missing_ok=True)
            dropped += 1
    for path in blobs.glob("*"):
        if re.fullmatch(r"[0-9a-f]{64}", path.name) and path.name not in used and path.stat().st_mtime < keep_since:
            freed += path.stat().st_size
            path.unlink(missing_ok=True)
    results = 0
    for path in (*spool.glob("accepted/*"), *spool.glob("lanes/*/outbox/*.done")):
        if (re.fullmatch(r"[0-9a-f]{64}|[0-9a-f]{32}\.done", path.name) and path.name.removesuffix(".done") not in live
                and path.stat().st_mtime < keep_since):
            path = io_path(path, extended=True)
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                freed, results = freed + size, results + 1
    return {"freed_bytes": freed, "results_dropped": results, "snapshots_dropped": dropped, "snapshots_kept": len(keep - {None}),
            "blobs_kept": len(used), "keep_since_s": keep_since}


class Controller:
    """Only the Worker_local writes control and accepted; worker ACLs grant inbox read/outbox write."""

    def __init__(self, root, clock=time.time, dispatch=None):
        # Dispatch, the issuing stage's own id, named in each lease it issues (the Training page's
        # active-lease overlay); None issues leases as before
        self.root, self.clock, self.dispatch = Path(root), clock, dispatch

    def accepted(self, request):
        path = self._accepted_path(digest(request), request)
        return path if path.is_dir() else None

    def _accepted_path(self, job, request):
        longest = max(map(windows_path_units, request["outputs"]), default=0) + len("/files/")
        return io_path(self.root / "accepted" / job, longest=longest)

    def issue(self, request, worker, *, replica=False):
        inbox = lane(self.root, worker, "inbox")
        job = digest(request)
        primary = lease_record(self.root, {"job": job})
        state = lease_record(self.root, {"job": job, "replica": replica})
        with locked(primary.with_suffix(".lock")):
            if self.accepted(request) is not None:
                return None
            now = self.clock()
            if replica:
                active = get(primary)
                if not active or active["expires"] <= now or active["worker"] == worker:
                    raise BlockingIOError("A replica requires an active primary on a different worker")
            old = get(state)
            if old and old["expires"] > now:
                if old["worker"] != worker:
                    raise BlockingIOError("Request already leased")
                lease = old
                if self.dispatch and old.get("dispatch") != self.dispatch:   # this stage collects it from now on
                    lease = {**old, "dispatch": self.dispatch}
                    save(state, lease)
            else:
                span = HEAVY_LEASE if heavy_request(request) else MAX_LEASE
                lease = {"job": job, "attempt": uuid.uuid4().hex, "worker": worker, "expires": now + TTL,
                         "deadline": now + span, "ceiling": now + RENEWALS * span, "sequence": -1, "request": request,
                         **({"replica": True} if replica else {}),
                         **({"dispatch": self.dispatch} if self.dispatch else {})}
                save(state, lease)
            save(inbox / f"{lease['attempt']}.json", lease)
            return lease

    def collect(self, lease, validate=None):
        self.collect_retry = None
        state = lease_record(self.root, lease)
        with locked(lease_record(self.root, {"job": lease["job"]}).with_suffix(".lock")):
            current = read(state)
            now = self.clock()
            if not identical(current, lease):
                raise ValueError("Stale lease")
            if accepted := self.accepted(current["request"]):
                return accepted
            # retire() sets expires to 0. The TTL itself is judged only after reading the desktop's heartbeat, so a
            # controller busy copying another result for over TTL seconds never expires a desktop that kept beating.
            if current["expires"] <= 0 or current["deadline"] <= now:
                raise TimeoutError("Lease expired")

            def retry(error):
                # Built-in open() on Windows reports a sharing violation or a file the desktop is replacing over SMB
                # (delete pending) as errno 13 without a winerror; Win32 calls report 5, 32 or 33. All are transient.
                number = getattr(error, "winerror", None)
                if number in (5, 32, 33) or (number is None and isinstance(error, PermissionError)):
                    self.collect_retry = failure_info(error)
                    return True
                return False

            def poll_record(path):
                try:
                    return get(path())
                except OSError as error:
                    if retry(error):   # retried on the next poll, until the lease's expiry below
                        return None
                    raise

            heartbeat = poll_record(lambda: heartbeat_path(self.root, current))
            if heartbeat and identical(current, heartbeat) and type(heartbeat.get("sequence")) is int:
                if heartbeat["sequence"] > current["sequence"]:
                    current["sequence"] = heartbeat["sequence"]
                    renew = current["deadline"] - now < 2 * TTL and current.get("ceiling", 0) > current["deadline"]
                    if renew:   # A worker still sending heartbeats can finish after the first deadline.
                        current["deadline"] = min(current["ceiling"], now + MAX_LEASE)
                    current["expires"] = min(current["deadline"], now + TTL)
                    try:
                        inbox = lane(self.root, current["worker"], "inbox") / f"{current['attempt']}.json"
                        if renew and inbox.is_file():   # the desk reads its deadline from its inbox copy; written first,
                            save(inbox, current)        # so a failed write renews again at the next poll
                        save(state, current)
                    except OSError as error:
                        if retry(error):
                            return None
                        raise
            receipt = poll_record(lambda: io_path(beneath(output_path(self.root, current), RECEIPT)))
            if receipt is None:
                if current["expires"] <= self.clock():
                    raise TimeoutError("Lease expired")
                return None
            # A receipt that arrives past the TTL but before the deadline, of a lease nobody retired, is still taken:
            # only this attempt holds the job (issue() and retire() run under the same lock) and it is fully checked.
            request = current["request"]
            if identical(current, receipt) and receipt.get("state") == "failed":
                raise WorkerFailed(receipt)
            output = output_path(self.root, current)
            if (not identical(current, receipt) or receipt.get("release") != request["release"]
                    or receipt.get("inputs") != request["inputs"] or receipt.get("state") != "done"
                    or names(receipt.get("files", ())) != request["outputs"] or output.is_symlink()):
                raise ValueError("Result does not match the active lease")
            dest = self._accepted_path(current["job"], request)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="verify-", dir=dest.parent) as tmp:
                checked = Path(tmp) / "result"
                for name, info in receipt["files"].items():
                    src = io_path(beneath(beneath(output, "files"), name))
                    copy_file(src, beneath(checked / "files", name), info, mtime=False)
                if validate is not None:
                    validate(checked / "files", receipt.get("detail", {}))
                save(checked / RECEIPT, receipt)
                publish_directory(checked, dest)
            return dest

    def retire(self, lease, *, reason=None):
        """The controller revokes the attempt before a different lane or local fallback can publish."""
        state = lease_record(self.root, lease)
        with locked(lease_record(self.root, {"job": lease["job"]}).with_suffix(".lock")):
            current = read(state)
            if identical(current, lease):
                current["expires"] = 0
                if reason is not None:
                    current["retired"] = {"at": self.clock(), **reason}
                save(state, current)
                (lane(self.root, current["worker"], "inbox") / f"{current['attempt']}.json").unlink(missing_ok=True)
