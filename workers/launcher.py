"""One persistent launcher per worker computer. It keeps the worker on the release the coordinator authorizes.

Trust: the release authorization (schema, release_id, sha256) is read only from a dedicated authorization root,
enrolled for the launcher alone (--release-auth, never in farm.json, which every runner release must keep reading
unchanged) and kept apart from the job spool and local work:
<release_auth>/<role>/release.authorization. There is no fallback to the job inbox. Before every use the launcher
reads the Windows owner and permissions of that file and every folder above it up to that root: each must be owned by,
and writable (including add, delete, delete-child, permission and owner changes) only by, the SIDs pinned in
--release-writer (repeated). Every folder above the root must also be unreplaceable: owned by and deletable,
re-permissionable or re-ownable only by a pinned SID or the platform (SYSTEM, Administrators, TrustedInstaller).
Broad groups never count. Without an enrolled root, a pin, or on any doubt, the authorization is refused. The ZIP
comes from the open release drop and is only transport: its SHA-256 must match the authorization.

One-time provisioning (administrator): on the Worker_local make the authorization root (for example
C:/example/b203-auth) with one folder per role, owned by the controller account, write only for that account,
SYSTEM and Administrators, read only for each desk's worker account, shared read only. The job spool keeps its own
permissions. On each desktop start the launcher with --release-auth <the share path> and one --release-writer per
pinned SID; farm.json stays byte-identical. Without them every desk refuses and stays on its current release.

Legacy runners have no stop marker: they pause between jobs but never end by themselves. The
launcher never kills one, so a switch away from a legacy runner waits (reason "waiting for the own runner...") until
the user closes that runner once; the launcher then starts the new release.

Switch: install and verify beside the active release, pause the own runner, wait until it reports the pause between
jobs, ask it to end between cycles (never killed), activate, start the new runner and require its exact release in the
status within a minute. Any failure, also a failed activate or start, restores the previous release and its runner. An
interrupted switch is completed or undone at the next start. Keep a manually paused worker paused. One runner per worker folder is
enforced by the runner itself, so an orphaned or old pinned runner makes the launcher wait instead of doubling up.

a lost share or any other transport error while fetching keeps the authorization and is retried with a backoff
capped at RETRY_MAX_S; only a digest, install or environment failure rejects that exact authorization. Started by the
stable worker_entry.py (--handover), the launcher ends with HANDOVER right after it activated a release whose
launcher differs from its own, before it starts the new runner; the entry then runs the new launcher, which completes
the switch. --check verifies the own release and enrollment only. --reject-active (from the entry, when the active
release's launcher failed its check) restores the previous release and rejects the active one.
  python -I -B launcher.py --farm <worker>\\farm.json --install-root <worker>\\store --release-auth <auth share>
         --release-writer <SID> [--release-writer <SID>...]"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from state import durable_replace  # noqa: E402
from tools.paths import bot_of, real_file  # noqa: E402
from tools.worker_farm import release as rel  # noqa: E402
from tools.worker_farm import spool as sf  # noqa: E402
from tools.worker_farm.runner import farm_config  # noqa: E402
from tools.worker_farm.worker_entry import launcher_of  # noqa: E402

DROP = "release-drop"
AUTH = "release.authorization"
STATE = "launcher.json"
CYCLE_S = 30      # how often the authorization is read
DRAIN_S = 900     # the longest wait for the runner to finish its job; the switch is tried again later
EXIT_S = 60       # the own runner ends between cycles within this time, or the switch is tried again later
START_S = 60      # a new runner must report its release within this time, or the previous release returns
RETRY_MAX_S = 1800   # the longest wait between fetch retries after a transport error
HANDOVER = 75     # exit code: a release with another launcher is active; the stable entry starts that launcher
BROAD = {"S-1-1-0", "S-1-5-11", "S-1-5-32-545", "S-1-5-32-546", "S-1-5-7", "S-1-5-2", "S-1-5-4"}
WRITE = 0x2 | 0x4 | 0x10 | 0x40 | 0x10000 | 0x40000 | 0x80000 | 0x10000000 | 0x40000000   # data, append, EA, child
#                                                    delete, delete, WRITE_DAC, WRITE_OWNER, GENERIC_ALL, GENERIC_WRITE
REPLACE = 0x40 | 0x10000 | 0x40000 | 0x80000 | 0x10000000   # what lets someone swap a folder above the root
PLATFORM = {"S-1-5-18", "S-1-5-32-544", "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"}


def _sid_text(advapi, kernel, sid):
    import ctypes
    out = ctypes.c_wchar_p()
    if not advapi.ConvertSidToStringSidW(sid, ctypes.byref(out)):
        raise OSError("unreadable SID")
    try:
        return out.value
    finally:
        kernel.LocalFree(out)


def acl(path, mask=WRITE):
    """(owner SID, SIDs with an applicable write-type allow entry) of a file or folder, from Windows itself. Raises
    OSError when anything cannot be read or is not understood (an object or callback allow entry, a NULL DACL)."""
    if sys.platform != "win32":
        raise OSError("Windows permissions are required")
    import ctypes
    from ctypes import wintypes
    advapi, kernel = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    advapi.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD,
                                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                             ctypes.POINTER(ctypes.c_void_p)]
    advapi.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    advapi.GetAclInformation.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.c_int]
    advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]
    kernel.LocalFree.argtypes = [ctypes.c_void_p]

    class SizeInfo(ctypes.Structure):
        _fields_ = [("count", wintypes.DWORD), ("used", wintypes.DWORD), ("free", wintypes.DWORD)]

    owner, dacl, descriptor = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    if advapi.GetNamedSecurityInfoW(str(path), 1, 0x1 | 0x4, ctypes.byref(owner), None, ctypes.byref(dacl), None,
                                    ctypes.byref(descriptor)):
        raise OSError("unreadable permissions")
    try:
        if not dacl.value or not owner.value:
            raise OSError("no DACL or no owner")   # a NULL DACL lets everyone write
        writers, info = set(), SizeInfo()
        if not advapi.GetAclInformation(dacl, ctypes.byref(info), ctypes.sizeof(info), 2):
            raise OSError("unreadable DACL")
        for index in range(info.count):
            ace = ctypes.c_void_p()
            if not advapi.GetAce(dacl, index, ctypes.byref(ace)):
                raise OSError("unreadable ACE")
            kind, flags = ctypes.c_ubyte.from_address(ace.value).value, ctypes.c_ubyte.from_address(ace.value + 1).value
            if flags & 0x08:   # inherit-only: does not apply to this object
                continue
            if kind in (5, 9, 11):
                raise OSError("object or callback allow entry")
            if kind == 0 and wintypes.DWORD.from_address(ace.value + 4).value & mask:
                writers.add(_sid_text(advapi, kernel, ace.value + 8))
        return _sid_text(advapi, kernel, owner.value), writers
    finally:
        kernel.LocalFree(descriptor)


def owner_controlled(path, allowed, *, until=None, read=acl) -> bool:
    """True only when path and every folder above it up to `until` (the authorization root, inclusive) is owned by and
    only writable (write, add, delete, delete-child, change permissions or owner) by the pinned `allowed` SIDs, and no
    folder above `until` can be swapped by anyone but those SIDs or the platform. A broad group never counts as
    allowed. Any read error or missing pin fails closed."""
    allowed = set(allowed or ()) - BROAD
    if not allowed:
        return False
    path = Path(path)
    chain, above = [path, *path.parents], []
    if until is not None:
        stop = Path(until)
        if stop not in chain:
            return False
        chain, above = chain[:chain.index(stop) + 1], chain[chain.index(stop) + 1:]
    try:
        for item in chain:
            owner, writers = read(item)
            if owner not in allowed or not writers <= allowed:
                return False
        for item in above:
            owner, writers = read(item, mask=REPLACE)
            if not {owner} | writers <= allowed | PLATFORM:
                return False
        return True
    except (OSError, ValueError, AttributeError):
        return False


def authorized(auth_root, role, allowed, trusted=owner_controlled):
    """The controller's release authorization for this worker from the dedicated root, or None when no root is
    enrolled, or it is absent, malformed or not trusted."""
    if not auth_root:
        return None
    try:
        path = sf.beneath(auth_root, f"{role}/{AUTH}")
        value = sf.get(path)
        if (not isinstance(value, dict) or value.get("schema") != sf.SCHEMA or not isinstance(value.get("sha256"), str)
                or len(value["sha256"]) != 64):
            return None
        rel.validate_release_id(value.get("release_id"))
        if not trusted(path, allowed, until=Path(auth_root)):
            return None
        return value
    except (OSError, ValueError, TypeError, rel.ReleaseError):
        return None


def enrollment(auth, writers, share, local):
    """The launcher-only release enrollment: an absolute auth root apart from the spool and local work, and SIDs."""
    writers = list(writers or ())
    if not all(isinstance(s, str) and re.fullmatch(r"S-1-\d+(?:-\d+)+", s) for s in writers):
        raise ValueError("B203 release writers must be SIDs")
    if auth is None:
        return None, writers   # nothing enrolled: every authorization is refused
    auth = Path(auth)
    if not auth.is_absolute():
        raise ValueError("B203 release auth root must be absolute")
    if any(a.is_relative_to(b) for a, b in ((auth, share), (share, auth), (auth, local), (local, auth))):
        raise ValueError("B203 release auth root must be apart from the spool and the local work")
    return auth, writers


class Handover(Exception):
    """The activated release carries another launcher; the stable entry continues the switch with it."""


class Launcher:
    def __init__(self, farm, install_root, *, release_auth=None, release_writers=(), python=sys.executable,
                 spawn=subprocess.Popen, clock=time.time, sleep=time.sleep, trusted=owner_controlled,
                 handover=False, reject=False, own=Path(__file__)):
        self.farm, self.store = Path(farm), Path(install_root)
        self.config, self.share, self.local = farm_config(self.farm)
        self.auth, self.writers = enrollment(release_auth, release_writers, self.share, self.local)
        self.role = self.config["role"]
        self.python, self.spawn, self.clock, self.sleep, self.trusted = python, spawn, clock, sleep, trusted
        self.child = None
        self.handover, self.reject, self.own = handover, reject, Path(own)
        self.local.mkdir(parents=True, exist_ok=True)

    # ---- small helpers -----------------------------------------------------------------------------------------
    def active(self):
        pointer = rel.read_current_pointer(self.store)
        return pointer.get("release_id") if pointer else None

    def state(self):
        return sf.get(self.local / STATE) or {}

    def note(self, **fields):
        state = {**self.state(), **fields, "at": self.clock()}
        state = {k: v for k, v in state.items() if v is not None}
        sf.save(self.local / STATE, state)
        try:
            sf.save(sf.beneath(sf.lane(self.share, self.role, "outbox"), STATE),
                    {"schema": sf.SCHEMA, "worker": self.role, **state})
        except OSError:
            pass   # the share may be away; the local record stays

    def status(self):
        try:
            return sf.get(sf.beneath(sf.lane(self.share, self.role, "outbox"), "worker.json")) or {}
        except (OSError, ValueError):
            return {}

    def alive(self):
        return self.child is not None and self.child.poll() is None

    def start(self, release_id):
        root = rel.release_dir_for_id(self.store, release_id)
        (self.local / "stop").unlink(missing_ok=True)
        self.child = self.spawn([self.python, "-I", "-B", str(root / "tools" / "worker_farm" / "runner.py"), "work",
                                 "--farm", str(self.farm)], cwd=str(root))
        return self.clock()

    def end(self):
        """Ask the own runner to end between cycles; it is never killed. True when it has ended."""
        if not self.alive():
            self.child = None
            return True
        (self.local / "stop").touch()
        end = self.clock() + EXIT_S
        while self.clock() < end:
            if self.child.poll() is not None:
                self.child = None
                return True
            self.sleep(2)
        (self.local / "stop").unlink(missing_ok=True)
        return False

    def drain(self):
        """Pause the own runner and wait until it reports that pause from between jobs."""
        (self.local / "paused").touch()
        since, end = self.clock(), self.clock() + DRAIN_S
        while self.clock() < end:
            beat = self.status()
            # mode "paused" is written only at the start of a runner cycle, never while a job runs
            if not self.alive() or (beat.get("mode") == "paused" and beat.get("at", 0) >= since
                                    and not list(self.local.glob("*.drain"))):
                return True
            self.sleep(2)
        return False

    def reported(self, release_id, since):
        end = since + START_S
        while self.clock() < end:
            beat = self.status()
            if beat.get("release") == release_id and beat.get("at", 0) >= since:
                return True
            if not self.alive():
                return False
            self.sleep(2)
        return False

    def lift(self, owner_pause):
        if not owner_pause:
            (self.local / "paused").unlink(missing_ok=True)

    # ---- the launcher's work -----------------------------------------------------------------------------------
    def reconcile(self):
        """After a reboot or a lost connection: drop half copies, finish or undo an interrupted switch, and make sure
        the active release still verifies (else the previous verified release returns)."""
        for part in (self.local / "staging").glob("*.partial"):
            part.unlink(missing_ok=True)
        state = self.state()
        switching = state.get("switching")
        current = self.active()
        if self.reject and current is not None and current != bot_of(self.own).name:
            want = authorized(self.auth, self.role, self.writers, self.trusted) or {}
            sha = (switching or {}).get("sha256") or (want.get("sha256") if want.get("release_id") == current else None)
            pointer = rel.read_current_pointer(self.store) or {}
            restored = self.restore((switching or {}).get("from") or pointer.get("previous_release_id"), current)
            failed = {**(state.get("failed") or {}), **({current: sha} if sha and restored != current else {})}
            self.lift((switching or {}).get("owner_pause", False))
            self.note(switching=None, failed=failed, active=restored,
                      reason="the new release's launcher failed its check; previous release restored")
            state, switching, current = self.state(), None, restored
        if switching:
            if current == switching["to"]:
                since = self.start(current)
                if self.reported(current, since):
                    self.lift(switching.get("owner_pause", False))
                    self.note(switching=None, active=current, reason="interrupted switch completed")
                    return current
                self.end()
                current = self.restore(switching.get("from"), current)
            self.lift(switching.get("owner_pause", False))
            self.note(switching=None, failed={**(state.get("failed") or {}), switching["to"]: switching["sha256"]},
                      reason="interrupted switch undone")
        if current is None:
            return None
        try:
            rel.verify(rel.release_dir_for_id(self.store, current), release_id=current, check_environment=True)
            return current
        except rel.ReleaseError as error:
            self.note(reason=f"active release no longer verifies: {str(error)[:200]}")
            return rel.rollback_release(self.store, role=self.role, check_environment=True)["release_id"]

    def restore(self, previous, current):
        """Point back to the previous verified release, if any; returns the release now active."""
        if previous and previous != current:
            try:
                rel.rollback_release(self.store, target_release_id=previous, role=self.role, check_environment=True)
                return previous
            except (OSError, ValueError, rel.ReleaseError) as error:
                self.note(reason=f"rollback failed: {str(error)[:200]}")
        return self.active()

    def fetch(self, want):
        """Copy the ZIP from the drop into local staging, check it against the authorization, install and verify."""
        name = f"okx-worker-{want['release_id']}.zip"
        staging = self.local / "staging"
        staging.mkdir(parents=True, exist_ok=True)
        part, zip_path = staging / (name + ".partial"), staging / name
        shutil.copyfile(sf.beneath(self.share, f"{DROP}/{name}"), part)
        if rel.sha256_file(part) != want["sha256"].lower():
            part.unlink(missing_ok=True)
            raise rel.ReleaseVerificationError("The ZIP does not match the authorized SHA-256")
        durable_replace(part, zip_path)
        rel.install_release(zip_path, self.store, expected_archive_sha256=want["sha256"].lower(),
                            require_archive_sha256=True)
        rel.verify(rel.release_dir_for_id(self.store, want["release_id"]), release_id=want["release_id"],
                   check_environment=True)
        zip_path.unlink(missing_ok=True)

    def switch(self, want, current):
        target, failed = want["release_id"], self.state().get("failed") or {}
        if failed.get(target) == want["sha256"]:
            return current   # this exact authorization failed here before; wait for a new one
        retry = (self.state().get("retry") or {}).get(target) or {}
        if retry.get("sha256") != want["sha256"]:
            retry = {}
        if self.clock() < retry.get("next", 0):
            return current
        try:
            self.fetch(want)
        except OSError as error:   # a lost share or disk hiccup: the same authorization is tried again later
            attempts = retry.get("attempts", 0) + 1
            self.note(retry={target: {"sha256": want["sha256"], "attempts": attempts,
                                      "next": self.clock() + min(CYCLE_S * 2 ** attempts, RETRY_MAX_S)}},
                      reason=f"transport: {type(error).__name__}; retry {attempts}")
            return current
        except (ValueError, rel.ReleaseError) as error:
            self.note(failed={**failed, target: want["sha256"]}, retry=None, reason=f"verify: {str(error)[:200]}")
            return current
        self.note(retry=None)
        owner_pause = (self.local / "paused").is_file()
        if not self.drain() or not self.end():
            self.lift(owner_pause)
            self.note(reason="waiting for the own runner to finish its job and end between cycles")
            return current
        self.note(switching={"from": current, "to": target, "sha256": want["sha256"], "owner_pause": owner_pause})
        try:
            rel.activate_release(self.store, target, role=self.role, check_environment=True)
            if self.handover:
                new = real_file(launcher_of(self.store, target))
                if not new.is_file() or rel.sha256_file(new) != rel.sha256_file(real_file(self.own)):
                    self.note(reason="handing over to the new release's launcher")
                    raise Handover(target)
            since = self.start(target)
            if self.reported(target, since):
                self.lift(owner_pause)
                self.note(switching=None, active=target, previous=current, reason="updated")
                return target
            reason = "the new runner did not report its release"
        except (OSError, ValueError, rel.ReleaseError, subprocess.SubprocessError) as error:
            reason = f"switch failed: {type(error).__name__}"
        self.end()
        current = self.restore(current, self.active())
        try:
            if current is not None:
                self.start(current)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            reason += f"; previous runner did not start: {type(error).__name__}"
        self.lift(owner_pause)
        self.note(switching=None, failed={**failed, target: want["sha256"]}, active=current, reason=reason)
        return current

    def step(self, current):
        """One cycle: follow the authorization and keep exactly one own runner alive."""
        if self.handover and self.auth and self.clock() - self.state().get("auth_checked_s", 0) >= CYCLE_S:
            try:
                # This runs under the boot task's identity, including its SMB logon.
                for folder in (self.auth, self.auth / self.role, self.farm.parent):
                    with os.scandir(folder) as entries:
                        next(entries, None)
            except OSError:
                self.note(auth_checked_s=self.clock(), auth_readable=False)
            else:
                self.note(auth_checked_s=self.clock(), auth_readable=True)
        want = authorized(self.auth, self.role, self.writers, self.trusted)
        if want and want["release_id"] != current:
            current = self.switch(want, current)
        if current is not None and not self.alive():
            if self.child is not None and self.child.poll() == 3:   # the runner found another one in this folder
                self.note(reason="another runner already works from this folder; not starting a second")
            self.start(current)
        return current

    def run(self):
        with sf.locked(self.local / "launcher.lock", attempts=1):
            current = self.reconcile()
            try:
                while True:
                    current = self.step(current)
                    self.sleep(CYCLE_S)
            except Handover:
                return HANDOVER

    def check(self):
        """The stable entry's check of this launcher: its own release verifies with the exact environment."""
        root = bot_of(self.own)
        rel.verify(root, release_id=root.name, check_environment=True)
        return 0


def pool_hosts():
    hosts = tuple(host.strip() for host in os.environ.get("OTE_WORKER_COORDINATORS", "").split(",") if host.strip())
    if not hosts:
        raise ValueError("Remote workers are off. Set OTE_WORKER_COORDINATORS to your coordinator hostname.")
    return hosts
POOL_POLL = 2
POOL_RETRY_MAX = 60   # A failing result is rebuilt at most once a minute, well inside its lease


class PoolClient:
    def __init__(self, host, ca, identity=None, *, port=sf.POOL_PORT, timeout=8, pin=None, mode=None):
        self.host, self.port, self.timeout = host, port, timeout
        self.pin, self.mode, self.peer = pin, mode, None
        self.context = ssl.create_default_context(cafile=str(ca))
        if identity:
            self.context.load_cert_chain(*map(str, identity))

    def request(self, method, path, body=None, *, receive=None):
        connection = http.client.HTTPSConnection(self.host, self.port, context=self.context, timeout=self.timeout)
        try:
            headers = {}
            if self.pin or path == "/mode":
                connection.connect()
                self.peer = hashlib.sha256(connection.sock.getpeercert(binary_form=True)).hexdigest()
                if self.pin and self.peer != self.pin:
                    raise ValueError("The POOL_LEAD coordinator certificate changed. Reconnect the worker.")
                if self.mode and path in ("/join", "/identity", "/worker-ready", "/lane"):
                    headers["X-OKX-Pool-Mode"] = self.mode
            if isinstance(body, dict):
                body = sf.canonical(body).encode()
                headers["Content-Type"] = "application/json"
            elif body is not None:
                headers["Content-Length"] = str(os.fstat(body.fileno()).st_size)
            connection.request(method, path, body, headers)
            with connection.getresponse() as response:
                if response.status == 409 and "X-OKX-Pool-Mode" in headers and path != "/lane":
                    raise ValueError("The POOL_LEAD coordinator mode changed. Reconnect the worker.")
                if response.status in (401, 403) or response.status == 409 and path == "/lane" and self.mode:
                    raise PermissionError("Pool worker approval is required")
                if response.status == 409 and method == "PUT":
                    return None
                if response.status != 200:
                    raise OSError(f"Pool returned HTTP {response.status}")
                if receive is not None:
                    receive(response)
                    return {}
                raw = response.read(sf.POOL_META + 1)
                if len(raw) > sf.POOL_META:
                    raise ValueError("Pool manifest is too large")
                try:
                    reply = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as error:
                    # A dropped connection can truncate a bounded read even after HTTP 200.
                    raise OSError("Invalid or incomplete Pool response") from error
                if not isinstance(reply, dict):
                    raise OSError("Pool response is not a JSON object")
                return reply
        finally:
            connection.close()

    def blob(self, path, target, record):
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < record["size"] + sf.DISK_RESERVE:
            raise OSError("Insufficient worker disk space")
        draft = target.with_name(f"write-{uuid.uuid4().hex}")

        def receive(response):
            left = record["size"]
            if int(response.getheader("Content-Length", "-1")) != left:
                raise ValueError("Pool blob size differs from its manifest")
            with draft.open("xb") as file:
                while left:
                    data = response.read(min(sf.POOL_CHUNK, left))
                    if not data:
                        raise OSError("Pool download ended early")
                    file.write(data)
                    left -= len(data)

        try:
            self.request("GET", path, receive=receive)
            sf.verify_file(draft.parent, draft.name, record, mtime=False)
            if "mtime_ns" in record:
                os.utime(draft, ns=(record["mtime_ns"], record["mtime_ns"]))
            durable_replace(draft, target)
        finally:
            draft.unlink(missing_ok=True)


def pool_release(client, data, release_id):
    """Stage only the files in the Engine's verified release manifest."""
    manifest = client.request("GET", "/manifest")
    rel._validate_manifest_structure(manifest)
    if manifest["release_id"] != release_id:
        raise ValueError("Pool release changed during verification")
    target = sf.beneath(data, f"releases/{sf.release_version(release_id)}")
    if target.is_dir():
        cached = rel.verify(target, release_id, check_environment=True)
        if cached["canonical_sha256"] != manifest["canonical_sha256"]:
            raise ValueError("Cached release differs from the coordinator's manifest")
        return target, cached
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pool-", dir=target.parent) as tmp:
        draft = Path(tmp) / "release"
        for name, info in manifest["files"].items():
            path = sf.beneath(draft, rel.validate_relpath(name))
            try:
                sf.copy_file(sf.beneath(ROOT, name), path, info, mtime=False)
            except (OSError, ValueError):
                client.blob(f"/release/{sf.version(info['sha256'])}", path, info)
        sf.save(draft / rel.MANIFEST_FILENAME, manifest)
        rel.verify(draft, release_id, check_environment=True)
        sf.publish_directory(draft, target)
    return target, manifest


def pool_copy(root, target, ca):
    """Prepare a fresh worker folder from the approved release and publishable data only."""
    from tools.worker_farm import controller, trigger

    profile = controller.membership(root)
    if not profile or profile["schema"] != controller.POOL_SCHEMA:
        raise ValueError("The B363 coordinator profile is required")
    target, root = target.resolve(), root.resolve()
    if target.exists() or target.is_relative_to(root):
        raise ValueError("Choose a new worker folder outside the running Engine")
    certificate = ca.read_text(encoding="ascii").strip()
    if (certificate.count("-----BEGIN CERTIFICATE-----") != 1
            or certificate.count("-----END CERTIFICATE-----") != 1
            or "PRIVATE" in certificate):
        raise ValueError("Provide the public POOL_LEAD CA certificate")
    ssl.create_default_context(cadata=certificate)
    pinned, share = profile["release"], profile["share"]
    manifest = rel.verify(pinned)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pool-copy-", dir=target.parent) as tmp:
        draft = Path(tmp) / "worker"
        for name, info in manifest["files"].items():
            path = rel.validate_relpath(name)
            sf.copy_file(sf.beneath(pinned, path), sf.beneath(draft, path), info, mtime=False)
        sf.save(draft / rel.MANIFEST_FILENAME, manifest)
        rel.verify(draft, manifest["release_id"])
        for name in ("Start OKX Desk.bat", "B175-Workers.ps1"):
            shutil.copyfile(sf.beneath(root, name), sf.beneath(draft, name))
        (draft / "worker-pool-ca.pem").write_text(certificate + "\n", encoding="ascii", newline="\n")
        # Current round inputs take priority where two published heads contain the same path.
        copied = set()
        for channel in sf.MIRROR_CHANNELS:
            stamp = (sf.get(sf.generation_head(share, channel)) or {}).get("current")
            if not stamp:
                continue
            generation = sf.read_generation(share, stamp)
            kind = "inputs" if channel == "round" else channel
            if generation["kind"] != kind:
                raise ValueError("Published input generation is in the wrong channel")
            for name, info in generation["files"].items():
                if name in copied:
                    continue
                if not trigger.generation_path(name, kind):
                    raise ValueError("Published input is outside the worker allowlist")
                source = sf.pool_input(share, root, sf.version(info["sha256"]))
                sf.copy_file(source, sf.beneath(draft, name), info)
                copied.add(name)
        sf.publish_directory(draft, target)


def enrollment_request(identity, cores, ram_gb):
    host = socket.gethostname()
    if any(host.casefold().split(".")[0] == address.casefold().split(".")[0]
           for address in pool_hosts()):
        raise ValueError("POOL_LEAD is the coordinator. Start the pool listener here.")
    name = re.sub(r"[^a-z0-9-]", "-", host.casefold()).strip("-")[:50].rstrip("-")
    return {"certificate": identity[0].read_text(encoding="ascii"), "name": name, "host": host,
            "cores": cores, "ram_gb": ram_gb}


def pool_discover(ca):
    selected = None
    for address in pool_hosts():
        client = PoolClient(address, ca, timeout=2)
        try:
            report = client.request("GET", "/mode")
        except (socket.gaierror, ConnectionRefusedError, TimeoutError) as error:
            if client.peer is None:
                continue
            raise ValueError("The verified POOL_LEAD coordinator did not report its mode.") from error
        except OSError as error:
            if client.peer is None and getattr(error, "winerror", None) in (10051, 10065):
                continue
            raise ValueError("The POOL_LEAD coordinator could not be verified or did not report its mode.") from error
        mode = report.get("mode") if isinstance(report, dict) else None
        if mode not in ("enrollment", "operating", "paused"):
            raise ValueError("The POOL_LEAD coordinator returned an unknown mode.")
        if selected and (selected[0], selected[2]) != (mode, client.peer):
            raise ValueError("The POOL_LEAD worker addresses disagree. Ask the owner to check the coordinator.")
        selected = selected or (mode, address, client.peer)
    if not selected:
        raise ValueError("The POOL_LEAD worker listener is offline or unreachable. Check the connection and try again.")
    return selected


def pool_pair(ca, identity, coordinator=None):
    """Request and verify approval, then exit without starting a worker or creating a data folder."""
    from tools.worker_farm.controller import ENROLL_S
    from tools.worker_farm.resources import _memory

    deadline = time.monotonic() + ENROLL_S
    request = enrollment_request(identity, os.cpu_count(), _memory()[0])
    fingerprint = hashlib.sha256(ssl.PEM_cert_to_DER_cert(request["certificate"])).hexdigest()
    print(f"Device fingerprint {fingerprint}", flush=True)
    if coordinator is None:
        print("On POOL_LEAD Training, choose Connect new worker and approve this fingerprint.", flush=True)
    mode, selected, pin = coordinator or (None, None, None)
    addresses = (selected,) if selected else pool_hosts()
    endpoint = "/worker-ready" if mode == "operating" else "/identity"
    options = {"mode": mode, "pin": pin} if coordinator else {}
    pending = False
    while time.monotonic() < deadline:
        for address in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                reply = PoolClient(address, ca, timeout=min(8, remaining), **options).request("POST", "/join", request)
                if reply.get("fingerprint") != fingerprint:
                    raise ValueError("POOL_LEAD returned a different device fingerprint")
                status = reply.get("status")
                if status in ("expired", "rejected", "revoked"):
                    print(f"Pairing {status}.", flush=True)
                    return 1
                if status == "pending" and not pending:
                    print("Waiting for fingerprint approval on POOL_LEAD Training" if coordinator else
                          "Pending approval on POOL_LEAD Training.", flush=True)
                    pending = True
                if status == "approved":
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    receipt = PoolClient(address, ca, identity, timeout=min(8, remaining), **options).request("GET", endpoint)
                    expected = "ready" if mode == "operating" else "paired"
                    if receipt.get("status") == "paused" and mode == "operating":
                        raise ValueError("Worker processing is paused on POOL_LEAD. Ask the owner to enable it.")
                    if receipt.get("status") != expected or receipt.get("fingerprint") != fingerprint:
                        raise ValueError("POOL_LEAD did not confirm this device fingerprint")
                    if mode != "operating":
                        print("Paired. Work is paused.", flush=True)
                    return 0
                if coordinator and status != "pending":
                    raise ValueError("The POOL_LEAD coordinator returned an unknown approval status.")
                break
            except PermissionError as error:
                if coordinator:
                    raise ValueError("Approval is required. On POOL_LEAD Training, choose Connect new worker and approve this fingerprint.") from error
            except ssl.SSLError as error:
                if coordinator:
                    raise ValueError("The POOL_LEAD coordinator or worker identity could not be verified over TLS.") from error
            except (OSError, http.client.HTTPException):
                if coordinator:
                    raise ValueError("The POOL_LEAD worker listener is offline or unreachable. Try again when it is back.")
                continue
        time.sleep(max(0, min(POOL_POLL, deadline - time.monotonic())))
    print("Pairing approval expired. On POOL_LEAD Training, open a new pairing window and try again." if coordinator else
          "Pairing timed out. Check the POOL_LEAD enrollment listener and open a new pairing window.", flush=True)
    return 1


class PoolWorker:
    def __init__(self, data, ca, identity, coordinator=None):
        self.data, self.ca, self.identity = data, ca, identity
        self.coordinator = coordinator
        self.share, self.local = data / "spool", data / "work"
        self.index, self.client, self.child = None, None, None
        self.active, self.desired, self.release_error = None, None, None
        self.launcher_release, self.ignored_launchers = None, ()
        self.retry = {}   # attempt -> (backoff seconds, monotonic time of the next try)
        self.closed = threading.Event()
        self.sync_now = threading.Event()

    def connect(self):
        if self.coordinator:
            from workers.pool_entry import connect_pinned

            return connect_pinned(self)
        from tools.worker_farm.resources import discover

        facts = discover(self.local)
        body = enrollment_request(self.identity, facts.get("logical_cpus"), facts.get("ram_gb"))
        for address in pool_hosts():
            try:
                status = PoolClient(address, self.ca).request("POST", "/join", body)["status"]
                if status in ("rejected", "revoked"):
                    raise ValueError(f"Pool worker was {status}")
                if status == "approved":
                    return PoolClient(address, self.ca, self.identity)
                return None
            except (OSError, http.client.HTTPException):
                continue
        return None

    def sync_inbox(self, index):
        role = index["lane"]
        inbox = sf.lane(self.share, role, "inbox")
        inbox.mkdir(parents=True, exist_ok=True)
        for path in inbox.iterdir():
            if sf._POOL_LEASE.fullmatch(path.name) and path.name not in index["entries"]:
                try:
                    path.unlink(missing_ok=True)
                except OSError as error:
                    print(f"Pool lease removal deferred for {path.name} ({type(error).__name__})", flush=True)
        sf.save(self.local / "pool.json", {"mode": index["mode"], "power": index["power"]})
        paused = self.local / "paused"
        if index["mode"] == "paused":
            paused.touch()
        else:
            paused.unlink(missing_ok=True)
        if self.active != index["release"]:
            return
        for name, value in index["entries"].items():
            if sf._POOL_LEASE.fullmatch(name) and value["request"]["release"] == self.active:
                path = sf.beneath(inbox, name)
                try:
                    try:
                        current = sf.get(path)
                    except (ValueError, RecursionError):
                        current = None
                    if current != value:
                        sf.save(path, value)
                except OSError as error:
                    print(f"Pool lease update deferred for {name} ({type(error).__name__})", flush=True)

    def events(self, client, index):
        role = index["lane"]
        out = sf.lane(self.share, role, "outbox")
        # Bound both the staged batch and the request while reading the outbox.
        batch, size = {}, 0

        def append(name, value):
            nonlocal batch, size
            try:
                entry = len(sf.canonical(value).encode()) + len(name) + 10
            except (TypeError, ValueError, RecursionError):
                return
            if entry > 2 * 1024**2:
                return
            if batch and size + entry > 1024**2:
                client.request("POST", "/events", batch)
                batch, size = {}, 0
            batch[name] = value
            size += entry

        verifying = self.active is None or self.active != index["release"]
        for path in out.glob("*.json"):
            if not sf._POOL_OUT.fullmatch(path.name) or (verifying and path.name == "worker.json"):
                continue
            try:
                if path.name.endswith(".heartbeat.json") and f"{path.name[:32]}.json" not in index["entries"]:
                    path.unlink(missing_ok=True)
                    continue
                value = sf.get(path)
                if not isinstance(value, dict):
                    continue
                if path.name.endswith(".heartbeat.json") and (out / f"{path.name[:32]}.done").is_dir():
                    # Preserve the lease while a finished bundle is being uploaded.
                    value["sequence"] += 1
                    sf.save(path, value)
            except (OSError, KeyError, TypeError, ValueError, RecursionError) as error:
                print(f"Pool event deferred for {path.name} ({type(error).__name__})", flush=True)
                continue
            append(path.name, value)
        if verifying:
            from tools.worker_farm.resources import pool_worker

            measured = pool_worker(self.local, index["power"])
            append("worker.json", {**measured, "schema": sf.SCHEMA, "release": self.active,
                                   "eligible": False, "reason": index.get("release_error") or self.release_error
                                   or "Verifying the release"})
        if batch:
            client.request("POST", "/events", batch)

    def data_file(self, client, name, info, subdir):
        stamp = sf.version(info["sha256"])
        target = sf.beneath(self.share, f"{subdir}/{stamp}")
        if target.is_file():
            sf.verify_file(target.parent, stamp, info, mtime=False, cache_hash=True)
            return 0
        try:
            sf.copy_file(sf.beneath(ROOT, name), target, info, mtime=False)
        except (OSError, ValueError):
            client.blob(f"/input/{stamp}", target, info)
            return info["size"]
        return 0

    def prepare(self, client, index):
        from tools.worker_farm import runner

        role = index["lane"]
        inbox = sf.lane(self.share, role, "inbox")
        out = sf.lane(self.share, role, "outbox")
        for name, value in index["entries"].items():
            match = sf._POOL_PREPARE.fullmatch(name)
            if not match:
                continue
            stamp = match[1]
            proof = sf.get(out / f"ready-{stamp}.json") or {}
            if proof.get("release") == self.active:
                continue
            inventory = client.request("GET", f"/snapshot/{stamp}")
            if sf.digest(inventory) != stamp:
                raise ValueError("Pool snapshot differs from its digest")
            for path, info in inventory.items():
                self.data_file(client, path, info, "blobs")
            sf.save(sf.beneath(self.share, f"snapshots/{stamp}.json"), inventory)
            sf.save(sf.beneath(inbox, name), value)
        runner.prepare(self.share, self.local, inbox, out, role, self.active)

    def mirror(self, client, index):
        from tools.worker_farm import trigger

        role = index["lane"]
        status = sf.lane(self.share, role, "outbox") / "pool-sync.json"
        revision = index["sync_revision"]
        heads = sf.digest({channel: head.get("current") for channel, head in index["generations"].items()})
        previous = sf.get(status) or {}
        if (previous.get("state") == "in_sync" and previous.get("heads") == heads
                and previous.get("revision") == revision and previous.get("release") == self.active):
            return
        started = time.time()
        transferred = 0
        missing, manifests, available = {}, {}, {}
        for channel, head in index["generations"].items():
            stamp = head.get("current")
            if not stamp:
                continue
            stamp = sf.version(stamp)
            saved = sf.beneath(self.share, f"generations/{stamp}.json")
            manifest = sf.read_generation(self.share, stamp) if saved.is_file() else client.request("GET", f"/generation/{stamp}")
            kind = "inputs" if channel == "round" else channel
            if sf.digest(manifest) != stamp or manifest["kind"] != kind:
                raise ValueError("Pool data generation differs from its digest")
            manifests[channel] = (stamp, manifest, head)
            for name, info in manifest["files"].items():
                if not trigger.generation_path(name, kind):
                    raise ValueError("Pool generation contains an ineligible path")
                stamp_file = sf.version(info["sha256"])
                target = sf.beneath(self.share, f"generation-data/{stamp_file}")
                if target.is_file():
                    continue
                try:
                    sf.verify_file(ROOT, name, info, mtime=False, cache_hash=True)
                    available[stamp_file] = (name, info)
                except (OSError, ValueError):
                    missing.setdefault(stamp_file, (name, info))

        def progress():
            groups, total = {}, 0
            for name, info in missing.values():
                group = name.split("/")[2] if name.startswith("logs/training/") else name.split("/")[0]
                groups[group] = groups.get(group, 0) + 1
                total += info["size"]
            sf.save(status, {"worker": role, "state": "syncing" if manifests else "waiting",
                             "heads": heads, "revision": revision, "release": self.active,
                             "started_s": started, "updated_s": time.time(), "transferred_bytes": transferred,
                             "missing_paths": sorted(name for name, _ in missing.values())[:20],
                             "missing_files": len(missing), "missing_bytes": total,
                             "eta_seconds": (total + sf.POOL_RATE - 1) // sf.POOL_RATE, "groups": groups})

        progress()
        for stamp, (name, info) in available.items():
            target = sf.beneath(self.share, f"generation-data/{stamp}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file():
                # The copy may be updated by its owner. Keep a separate immutable cache.
                transferred += self.data_file(client, name, info, "generation-data")
        for stamp, (name, info) in list(missing.items()):
            if self.closed.is_set():
                return
            transferred += self.data_file(client, name, info, "generation-data")
            del missing[stamp]
            progress()
        for channel, (stamp, manifest, head) in manifests.items():
            sf.save(sf.beneath(self.share, f"generations/{stamp}.json"), manifest)
            sf.save(sf.generation_head(self.share, channel), head)
        proofs = trigger.sync_generations(self.share, self.local, role, self.active, source=ROOT)
        if manifests and all(proofs.get(channel, {}).get("state") == "verified" for channel in manifests):
            verified = time.time()
            sf.save(status, {"worker": role, "state": "in_sync", "missing_files": 0, "missing_bytes": 0,
                             "heads": heads, "revision": revision, "release": self.active,
                             "started_s": started, "updated_s": verified, "verified_s": verified,
                             "transferred_bytes": transferred, "missing_paths": [], "eta_seconds": 0, "groups": {}})

    def results(self, client, index):
        role = index["lane"]
        seen = set()
        for folder in sf.lane(self.share, role, "outbox").glob("*.done"):
            attempt = folder.name.removesuffix(".done")
            if not sf._POOL_LEASE.fullmatch(attempt + ".json"):
                continue
            seen.add(attempt)
            uploaded = folder.with_suffix(".uploaded")
            live = f"{attempt}.json" in index["entries"]
            # One result never blocks the others; any error, local or remote, waits its own backoff.
            delay, due = self.retry.get(attempt, (POOL_POLL / 4, 0))
            if time.monotonic() < due:
                continue
            try:
                if uploaded.is_file():
                    if not live:
                        shutil.rmtree(sf.beneath(folder.parent, folder.name))
                        uploaded.unlink(missing_ok=True)
                elif live:   # No upload for a lease the coordinator does not list; runner.set_aside_dead decides
                    self.upload(client, folder, attempt)
                    uploaded.touch()
            except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as error:
                delay = min(POOL_RETRY_MAX, delay * 4)
                self.retry[attempt] = (delay, time.monotonic() + delay)
                print(f"Pool result {attempt} deferred ({type(error).__name__})", flush=True)
                continue
            self.retry.pop(attempt, None)
        for attempt in self.retry.keys() - seen:
            del self.retry[attempt]

    def upload(self, client, folder, attempt):
        receipt = sf.read(sf.beneath(folder, sf.RECEIPT))
        if not isinstance(receipt, dict) or not isinstance(receipt.get("files", {}), dict):
            raise ValueError("Invalid result receipt")
        with tempfile.TemporaryFile(dir=self.local) as file:
            with zipfile.ZipFile(file, "w") as archive:
                archive.write(sf.beneath(folder, sf.RECEIPT), sf.RECEIPT)
                for name in receipt.get("files", {}):
                    archive.write(sf.beneath(folder, f"files/{name}"), f"files/{name}")
            file.seek(0)
            if client.request("PUT", f"/result/{attempt}", file) is None:
                raise ValueError("Pool refused the result")   # an old listener's 409: not stored, keep it

    def background(self, action, delay):
        while not self.closed.is_set():
            index, client = self.index, self.client
            if index is not None and client is not None:
                try:
                    action(client, index)
                except (OSError, ValueError, RuntimeError, http.client.HTTPException, KeyError) as error:
                    print(f"Pool transfer deferred ({type(error).__name__})", flush=True)
            self.sync_now.wait(delay)

    def stage_worker(self, client, index):
        from workers.pool_entry import stage_worker

        return stage_worker(self, client, index)

    def stage_release(self, client, index):
        from workers.pool_entry import stage_release

        return stage_release(self, client, index)

    def run(self):
        from workers.pool_entry import run_session

        return run_session(self)


def pool_main(argv):
    parser = argparse.ArgumentParser(description="HTTPS Training worker")
    actions = ("pool-worker", "pool-server", "pool-copy", "pool-pair", "pool-discover")
    parser.add_argument("action", choices=actions)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--ca", type=Path)
    parser.add_argument("--certificate", type=Path)
    parser.add_argument("--private", type=Path)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--allow-from", action="append", default=[], metavar="CIDR")
    parser.add_argument("--enrollment-only", action="store_true")
    parser.add_argument("--coordinator")
    args = parser.parse_args(argv)
    if args.enrollment_only and args.action != "pool-server":
        parser.error("--enrollment-only applies only to pool-server")
    if args.action == "pool-discover" or args.coordinator:
        if args.ca is None:
            parser.error("Automatic connection requires --ca")
        try:
            if args.action == "pool-discover":
                print(",".join(pool_discover(args.ca)), flush=True)
                return 0
            mode, address, pin = coordinator = tuple(args.coordinator.split(","))
            if (address not in pool_hosts() or not re.fullmatch(r"[a-f0-9]{64}", pin)
                    or (args.action, mode) not in (("pool-pair", "enrollment"), ("pool-worker", "operating"))):
                raise ValueError("The verified POOL_LEAD coordinator is required.")
            if args.certificate is None or args.private is None or mode == "operating" and args.data is None:
                parser.error("Automatic connection requires the worker identity and, for operation, its data folder")
            identity = (args.certificate.resolve(), args.private.resolve())
            status = pool_pair(args.ca, identity, coordinator)
            if status or mode == "enrollment":
                return status
            from workers.pool_entry import serve

            return serve(args.data.resolve(), args.ca.resolve(), identity, coordinator)
        except (OSError, ValueError, http.client.HTTPException) as error:
            print(f"Could not connect to POOL_LEAD. {error}", file=sys.stderr, flush=True)
            return 1
    if args.action == "pool-copy":
        if args.data is None or args.ca is None:
            parser.error("pool-copy requires --data and the public --ca")
        pool_copy(ROOT, args.data, args.ca)
        return 0
    if args.certificate is None or args.private is None:
        parser.error("a certificate and its private key are required")
    if args.action == "pool-pair":
        if args.ca is None or args.data is not None:
            parser.error("pool-pair requires --ca and uses no --data folder")
        try:
            return pool_pair(args.ca, (args.certificate, args.private))
        except (OSError, ValueError) as error:
            print(f"Pairing refused: {error}", file=sys.stderr, flush=True)
            return 1
    if args.action == "pool-server":
        with sf.make_pool_server(ROOT, args.certificate, args.private, bind=args.bind,
                                 allowed_sources=args.allow_from, enrollment_only=args.enrollment_only) as server:
            server.serve_forever()
    else:
        if args.data is None or args.ca is None:
            parser.error("pool-worker requires --data and --ca")
        from workers.pool_entry import serve

        return serve(args.data.resolve(), args.ca.resolve(), (args.certificate.resolve(), args.private.resolve()))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("pool-worker", "pool-server", "pool-copy", "pool-pair", "pool-discover"):
        return pool_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farm", required=True, type=Path)
    parser.add_argument("--install-root", required=True, type=Path)
    parser.add_argument("--release-auth", type=Path)
    parser.add_argument("--release-writer", action="append", default=[])
    parser.add_argument("--handover", action="store_true", help="started by worker_entry.py")
    parser.add_argument("--reject-active", action="store_true", help="the active release's launcher failed")
    parser.add_argument("--check", action="store_true", help="verify the own release and enrollment, then end")
    args = parser.parse_args(argv)
    try:
        launcher = Launcher(args.farm, args.install_root, release_auth=args.release_auth,
                            release_writers=args.release_writer, handover=args.handover, reject=args.reject_active)
        return launcher.check() if args.check else launcher.run()
    except BlockingIOError:
        print("launcher already runs on this computer", file=sys.stderr)
        return 2
    except (OSError, ValueError, rel.ReleaseError) as error:
        print(f"launcher unavailable ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
