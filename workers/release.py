"""Pinned, verifiable portable worker release packaging and verification.

Builds an immutable worker release ZIP from explicit allowlisted Git blobs at an
exact commit, optionally compiling its pinned Rust prefilter. Pins Python and dependency versions into a canonical release_id,
writes an outer archive SHA256 sidecar, installs atomically into versioned
directories without symlinks/junctions, and verifies releases before execution.

Active worker tasks resolve their release strictly from the task's release_id
and release_root; they never read current.json or the live bot checkout."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from state import atomic_write, durable_replace  # noqa: E402
from tools.paths import WORKER_ALLOWLIST, real_file  # noqa: E402

SCHEMA_VERSION = "b175.worker_release.v1"
POINTER_SCHEMA_VERSION = "b175.worker_pointer.v1"
MANIFEST_FILENAME = "release_manifest.json"
CURRENT_POINTER_FILENAME = "current.json"
RELEASES_DIRNAME = "releases"
VALID_ROLES = ("controller", "worker_local", "pool_lead", "worker_peer")
CHUNK_SIZE = 1 << 20
GIT_EXE = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
SAFE_RELEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
FIXED_ZIP_DT = (2026, 1, 1, 0, 0, 0)
FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

DEFAULT_ALLOWLIST: Tuple[str, ...] = WORKER_ALLOWLIST   # Owned by tools/paths.py

DEFAULT_DEPENDENCY_ALLOWLIST: Tuple[str, ...] = (
    "lightgbm",
    "llvmlite",
    "numba",
    "numpy",
    "pyarrow",
    "requests",
    "scipy",
)

# Heavy-step packages pinned from Worker_local .venv-agent (installed on desktops by Admin, absent in Worker_local .venv).
AGENT_DEPENDENCY_PINS: Dict[str, str] = {
    "catboost": "1.2.10",
    "optuna": "5.1.0",
    "river": "0.27.0",
    "xgboost": "3.4.1",
}

FORBIDDEN_DIR_SEGMENTS = frozenset({
    "data",
    "live",
    "logs",
    "log",
    "state",
    "models",
    "model",
    "backups",
    "backup",
    "dist",
    ".venv",
    ".venv-agent",
    ".git",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    ".obsidian",
    "artifacts",
    "graphify-out",
})

WINDOWS_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})

FORBIDDEN_FILE_PATTERNS = (
    re.compile(r"settings", re.IGNORECASE),
    re.compile(r"coinalyze", re.IGNORECASE),
    re.compile(r"coinbase.*api", re.IGNORECASE),
    re.compile(r"(secret|token|credential|password|apikey|api_key|private)", re.IGNORECASE),
    re.compile(r"(^|[^a-z0-9])keys?([^a-z0-9]|$)", re.IGNORECASE),
    re.compile(r"^\.env($|\.)", re.IGNORECASE),
    re.compile(r"\.(key|pem|pfx|p12|env)$", re.IGNORECASE),
)

CONTENT_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r'"(?:api_key|secret_key|passphrase|password|access_token)"\s*:\s*"(?!YOUR_|\.\.\.)[^"]+"', re.IGNORECASE),
)


class ReleaseError(RuntimeError):
    """Base error for worker release packaging, installation, and verification."""


class ReleaseBuildError(ReleaseError):
    """Raised when building a pinned worker release archive fails."""


class ReleaseVerificationError(ReleaseError):
    """Raised when a release archive or directory fails integrity or policy verification."""


class EnvironmentMismatchError(ReleaseVerificationError):
    """Raised when Python or dependency versions do not match the pinned manifest."""


def _atomic_write_text(path: Path, text: str) -> None:
    atomic_write(path, text.encode("utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK_SIZE), b""):
            h.update(block)
    return h.hexdigest()


def source_matches(root, files, name, expected_sha=None):
    """Compare the real source with the worker manifest member at that path."""
    root = Path(root).absolute()
    try:
        source = real_file(root / name)
        member = files.get(source.relative_to(root).as_posix())
        return bool(member and member.get("sha256") == (sha256_file(source) if expected_sha is None else expected_sha))
    except (OSError, ValueError):
        return False


LAUNCH_ONLY = ("workers/pool_entry.py",)   # they start a PC's worker, never a calculation


def differing(root, files, skip=()):
    """The shipped files this folder holds in another version or not at all. A document never changes a part."""
    out = []
    for name, member in files.items():
        if name in skip or name.startswith("documentatie/"):
            continue
        try:
            same = sha256_file(Path(root) / name) == member["sha256"]
        except OSError:
            same = False
        if not same:
            out.append(name)
    return out


def _is_reparse_point(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction) and is_junction():
        return True
    if os.name == "nt":
        try:
            st = os.lstat(path)
            return bool(getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT)
        except OSError:
            return False
    return False


def assert_no_reparse_point(path: Path) -> None:
    """Reject symlinks and Windows NTFS junctions."""
    if _is_reparse_point(path):
        raise ReleaseVerificationError(f"Symlink or reparse point is forbidden: {path}")


def validate_release_id(release_id: str) -> str:
    if not isinstance(release_id, str) or not SAFE_RELEASE_ID_RE.fullmatch(release_id) or ".." in release_id:
        raise ReleaseVerificationError(f"Invalid release_id: {release_id!r}")
    return release_id


def validate_relpath(rel: str) -> str:
    """Validate an archive/release relative POSIX path against traversal and forbidden names."""
    if not isinstance(rel, str) or not rel:
        raise ReleaseVerificationError(f"Empty or non-string relative path: {rel!r}")
    if "\\" in rel or ":" in rel or rel.startswith("/") or rel.endswith("/"):
        raise ReleaseVerificationError(f"Unsafe relative path: {rel!r}")
    if any(ord(ch) < 32 for ch in rel):
        raise ReleaseVerificationError(f"Control character in path: {rel!r}")
    parts = rel.split("/")
    for idx, seg in enumerate(parts):
        if not seg or seg in (".", ".."):
            raise ReleaseVerificationError(f"Path traversal segment in {rel!r}")
        if seg.endswith((" ", ".")):
            raise ReleaseVerificationError(f"Trailing dot/space in path segment: {rel!r}")
        stem = seg.split(".", 1)[0].lower()
        if stem in WINDOWS_RESERVED_NAMES:
            raise ReleaseVerificationError(f"Windows reserved filename in path: {rel!r}")
        lower_seg = seg.lower()
        if idx < len(parts) - 1 and lower_seg in FORBIDDEN_DIR_SEGMENTS:
            raise ReleaseVerificationError(f"Forbidden directory segment {seg!r} in {rel!r}")
        if idx == len(parts) - 1:
            if lower_seg in FORBIDDEN_DIR_SEGMENTS:
                raise ReleaseVerificationError(f"Forbidden filename {seg!r} in {rel!r}")
            for rx in FORBIDDEN_FILE_PATTERNS:
                if rx.search(seg):
                    raise ReleaseVerificationError(f"Forbidden config/key/private filename: {rel!r}")
    if rel == MANIFEST_FILENAME or rel == CURRENT_POINTER_FILENAME:
        raise ReleaseVerificationError(f"Reserved metadata filename cannot be in payload: {rel!r}")
    return rel


def scan_blob_safety(rel: str, data: bytes) -> None:
    """Reject blobs containing raw private keys or filled JSON credentials."""
    if b"\x00" in data[:4096]:
        return
    text = data.decode("utf-8", errors="ignore")
    for rx in CONTENT_SECRET_PATTERNS:
        if rx.search(text):
            raise ReleaseBuildError(f"Secret-like content detected in {rel}")


def _run_git(repo_root: Path, args: Sequence[str], *, text: bool = True) -> Any:
    cmd = [GIT_EXE, "-C", str(repo_root), *args]
    res = subprocess.run(cmd, capture_output=True, text=text, check=False)
    if res.returncode != 0:
        err = res.stderr if text else res.stderr.decode("utf-8", errors="replace")
        raise ReleaseBuildError(f"git {' '.join(args)} failed: {err.strip()}")
    return res.stdout


def _git_tree_entries(repo_root: Path, commit_sha: str) -> Dict[str, Tuple[str, str, str]]:
    """Return {posix_path: (mode, obj_type, obj_sha)} for all entries at commit_sha."""
    raw = _run_git(repo_root, ["ls-tree", "-r", "-z", commit_sha], text=False)
    out: Dict[str, Tuple[str, str, str]] = {}
    for entry in raw.split(b"\x00"):
        if not entry:
            continue
        header, path_b = entry.split(b"\t", 1)
        mode_b, obj_type_b, sha_b = header.decode("ascii").split(" ")
        path_s = path_b.decode("utf-8")
        out[path_s] = (mode_b, obj_type_b, sha_b)
    return out


def resolve_dependencies(
    dependency_allowlist: Optional[Sequence[str] | Mapping[str, str]] = None,
    *,
    installed_packages: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Resolve exact pinned dependency versions read-only without installing anything."""
    include_agent_pins = dependency_allowlist is None
    if dependency_allowlist is None:
        names: Iterable[str] = DEFAULT_DEPENDENCY_ALLOWLIST
    elif isinstance(dependency_allowlist, Mapping):
        resolved: Dict[str, str] = {}
        for k, v in sorted(dependency_allowlist.items()):
            name = str(k).strip()
            ver = str(v).strip()
            if not name or not ver:
                raise ReleaseBuildError(f"Invalid dependency pin: {k!r}={v!r}")
            resolved[name] = ver
        return resolved
    else:
        names = dependency_allowlist

    out: Dict[str, str] = {}
    for raw_name in sorted({str(n).strip() for n in names if str(n).strip()}):
        if installed_packages is not None:
            ver = _lookup_installed_version(raw_name, installed_packages)
            if ver is None:
                raise ReleaseBuildError(f"Required dependency not installed: {raw_name}")
        else:
            try:
                ver = importlib_metadata.version(raw_name)
            except importlib_metadata.PackageNotFoundError as exc:
                raise ReleaseBuildError(f"Required dependency not installed: {raw_name}") from exc
        out[raw_name] = ver
    if include_agent_pins:
        for pkg_name, pinned_ver in sorted(AGENT_DEPENDENCY_PINS.items()):
            if installed_packages is not None:
                actual_ver = _lookup_installed_version(pkg_name, installed_packages)
            else:
                try:
                    actual_ver = importlib_metadata.version(pkg_name)
                except importlib_metadata.PackageNotFoundError:
                    actual_ver = None
            if actual_ver is not None and actual_ver != pinned_ver:
                raise ReleaseBuildError(
                    f"Pinned agent dependency mismatch for {pkg_name}: {actual_ver} != {pinned_ver}"
                )
            out[pkg_name] = pinned_ver
    return out


def _lookup_installed_version(pkg_name: str, installed_packages: Mapping[str, str]) -> Optional[str]:
    if pkg_name in installed_packages:
        return installed_packages[pkg_name]
    norm = re.sub(r"[-_.]+", "-", pkg_name).lower()
    for k, v in installed_packages.items():
        if re.sub(r"[-_.]+", "-", str(k)).lower() == norm:
            return v
    return None


def canonical_release_inputs(
    *,
    schema: str,
    commit_sha: str,
    python_version: str,
    dependencies: Mapping[str, str],
    files: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return the canonical JSON structure hashed to produce canonical_sha256 and release_id."""
    return {
        "schema": str(schema),
        "commit_sha": str(commit_sha),
        "python_version": str(python_version),
        "dependencies": {str(k): str(dependencies[k]) for k in sorted(dependencies)},
        "files": {
            str(path): {
                "sha256": str(files[path]["sha256"]),
                "size": int(files[path]["size"]),
            }
            for path in sorted(files)
        },
    }


def compute_release_id(
    *,
    schema: str,
    commit_sha: str,
    python_version: str,
    dependencies: Mapping[str, str],
    files: Mapping[str, Mapping[str, Any]],
) -> Tuple[str, str]:
    """Compute (release_id, canonical_sha256) deterministically from canonical inputs."""
    payload = canonical_release_inputs(
        schema=schema,
        commit_sha=commit_sha,
        python_version=python_version,
        dependencies=dependencies,
        files=files,
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    canonical_sha256 = sha256_bytes(encoded)
    release_id = f"b175-{commit_sha[:12]}-{canonical_sha256[:16]}"
    return release_id, canonical_sha256


def _zip_info(rel: str, mode: str) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=rel, date_time=FIXED_ZIP_DT)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3  # Unix external_attr encoding for regular files
    perm = 0o100755 if mode == "100755" else 0o100644
    zi.external_attr = perm << 16
    return zi


def _build_replay_dll(rustc: Path | str, blobs: Mapping[str, bytes], built=None) -> Tuple[str, bytes, str]:
    """built: the DLL this desk already runs. It must still be the one the selected commit pins."""
    from tools.paths import REPLAY_PREFILTER_DLL, REPLAY_PREFILTER_DLL_SHA256, REPLAY_PREFILTER_SOURCE

    pin = f'REPLAY_PREFILTER_DLL_SHA256 = "{REPLAY_PREFILTER_DLL_SHA256}"'.encode("ascii")
    if (pin not in blobs.get("tools/paths.py", b"").splitlines()
            or not {REPLAY_PREFILTER_SOURCE, "engine/learning/backtest.py"} <= blobs.keys()):
        raise ReleaseBuildError("Native replay requires the matching pin, loader and Rust source in the selected commit")
    if built is not None:
        data = Path(built).read_bytes()
        if sha256_bytes(data) != REPLAY_PREFILTER_DLL_SHA256:
            raise ReleaseBuildError("The installed replay DLL does not match its pinned SHA-256")
        return REPLAY_PREFILTER_DLL, data, REPLAY_PREFILTER_SOURCE

    target = "x86_64-pc-windows-gnu"
    revision = "ed61e7d7e242494fb7057f2657300d9e77bb4fcb"
    try:
        compiler = Path(rustc).resolve(strict=True)
        linker = compiler.parent.parent / "lib" / "rustlib" / target / "bin/self-contained/x86_64-w64-mingw32-gcc.exe"
        with tempfile.TemporaryDirectory(prefix="replay-prefilter-") as work:
            src = Path(work) / Path(REPLAY_PREFILTER_SOURCE).name
            src.write_bytes(blobs[REPLAY_PREFILTER_SOURCE])
            options = dict(cwd=work, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60)
            version = subprocess.run([compiler, "-vV"], **options).stdout.splitlines()
            if not {f"commit-hash: {revision}".encode(), f"host: {target}".encode(),
                    b"release: 1.91.1"} <= set(version) or not linker.is_file():
                raise ReleaseBuildError(f"Native replay requires the Rust 1.91.1 {target} toolchain and its bundled linker")
            subprocess.run(
                [compiler, "--edition=2021", "--crate-type=cdylib", "--target", target,
                 "-C", "opt-level=3", "-C", "panic=abort", "-C", "strip=symbols", "-C", "link-self-contained=yes",
                 "-C", f"linker={linker}", "-C", "link-arg=-Wl,--no-insert-timestamp", src.name],
                **options,
            )
            data = src.with_name(Path(REPLAY_PREFILTER_DLL).name).read_bytes()
    except subprocess.CalledProcessError as exc:
        raise ReleaseBuildError(f"Rust prefilter compilation failed: {exc.stderr.decode(errors='replace').strip()}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReleaseBuildError(f"Rust prefilter build failed: {exc}") from exc
    if sha256_bytes(data) != REPLAY_PREFILTER_DLL_SHA256:
        raise ReleaseBuildError("Rust prefilter output does not match the pinned DLL SHA-256")
    return REPLAY_PREFILTER_DLL, data, REPLAY_PREFILTER_SOURCE


def build_release(
    repo_root: Path | str,
    out_dir: Path | str,
    *,
    commit: str = "HEAD",
    allowlist: Optional[Sequence[str]] = None,
    extra_allowlist: Optional[Sequence[str]] = None,
    dependency_allowlist: Optional[Sequence[str] | Mapping[str, str]] = None,
    python_version: Optional[str] = None,
    installed_packages: Optional[Mapping[str, str]] = None,
    zip_name: Optional[str] = None,
    rustc: Optional[Path | str] = None,
    replay_dll: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Build one portable pinned release ZIP from explicit allowlisted Git blobs."""
    repo = Path(repo_root)
    out = Path(out_dir)
    if not repo.is_dir():
        raise ReleaseBuildError(f"Repository directory not found: {repo}")

    commit_sha = _run_git(repo, ["rev-parse", "--verify", f"{commit}^{{commit}}"]).strip().lower()
    if not COMMIT_SHA_RE.fullmatch(commit_sha):
        raise ReleaseBuildError(f"Unexpected commit SHA: {commit_sha!r}")
    created_utc = _run_git(repo, ["show", "-s", "--format=%cI", commit_sha]).strip() or "1970-01-01T00:00:00Z"

    tree = _git_tree_entries(repo, commit_sha)
    raw_list = list(allowlist if allowlist is not None else DEFAULT_ALLOWLIST)
    if extra_allowlist:
        raw_list.extend(extra_allowlist)
    if not raw_list:
        raise ReleaseBuildError("Allowlist cannot be empty")

    selected: List[str] = sorted({validate_relpath(p) for p in raw_list})
    from tools.paths import REPLAY_PREFILTER_DLL

    if REPLAY_PREFILTER_DLL in (rel.casefold() for rel in selected):
        raise ReleaseBuildError("The replay DLL must be built from pinned Rust source")
    blobs: Dict[str, bytes] = {}
    files_meta: Dict[str, Dict[str, Any]] = {}

    for rel in selected:
        if rel not in tree:
            raise ReleaseBuildError(f"Allowlisted path missing at commit {commit_sha}: {rel}")
        mode, obj_type, blob_sha = tree[rel]
        if obj_type != "blob" or mode not in ("100644", "100755"):
            raise ReleaseBuildError(f"Allowlisted path must be a regular Git blob ({mode} {obj_type}): {rel}")
        blob_bytes = _run_git(repo, ["cat-file", "blob", blob_sha], text=False)
        scan_blob_safety(rel, blob_bytes)
        blobs[rel] = blob_bytes
        files_meta[rel] = {
            "sha256": sha256_bytes(blob_bytes),
            "size": len(blob_bytes),
            "blob_sha": blob_sha,
            "mode": mode,
        }

    if rustc is not None or replay_dll is not None:
        rel, data, source = _build_replay_dll(rustc, blobs, replay_dll)
        blobs[rel] = data
        files_meta[rel] = {"sha256": sha256_bytes(data), "size": len(data), "mode": "100644", "generated_from": source}

    py_ver = str(python_version or platform.python_version()).strip()
    if not py_ver:
        raise ReleaseBuildError("python_version cannot be empty")
    deps = resolve_dependencies(dependency_allowlist, installed_packages=installed_packages)
    release_id, canonical_sha256 = compute_release_id(
        schema=SCHEMA_VERSION,
        commit_sha=commit_sha,
        python_version=py_ver,
        dependencies=deps,
        files=files_meta,
    )

    manifest: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "release_id": release_id,
        "canonical_sha256": canonical_sha256,
        "commit_sha": commit_sha,
        "created_utc": created_utc,
        "python_version": py_ver,
        "dependencies": deps,
        "files": files_meta,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out.mkdir(parents=True, exist_ok=True)
    archive_name = zip_name or f"okx-worker-{release_id}.zip"
    if "/" in archive_name or "\\" in archive_name or ".." in archive_name:
        raise ReleaseBuildError(f"Invalid zip_name: {archive_name!r}")
    zip_path = out / archive_name
    tmp_zip = out / f".{archive_name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with tmp_zip.open("wb") as fh:
            with zipfile.ZipFile(fh, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(_zip_info(MANIFEST_FILENAME, "100644"), manifest_bytes)
                for rel in sorted(blobs):
                    zf.writestr(_zip_info(rel, files_meta[rel]["mode"]), blobs[rel])
            fh.flush()
            os.fsync(fh.fileno())
        durable_replace(tmp_zip, zip_path)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

    archive_sha256 = sha256_file(zip_path)
    archive_size = zip_path.stat().st_size
    sha_path = zip_path.with_name(zip_path.name + ".sha256")
    _atomic_write_text(sha_path, f"{archive_sha256} *{zip_path.name}\n")

    return {
        "release_id": release_id,
        "canonical_sha256": canonical_sha256,
        "commit_sha": commit_sha,
        "zip_path": str(zip_path),
        "sha256_path": str(sha_path),
        "archive_sha256": archive_sha256,
        "archive_size": archive_size,
        "manifest": manifest,
    }


def _validate_manifest_structure(manifest: Any) -> Dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ReleaseVerificationError("Manifest must be a JSON object")
    if manifest.get("schema") != SCHEMA_VERSION:
        raise ReleaseVerificationError(
            f"Incompatible release schema {manifest.get('schema')!r}; expected {SCHEMA_VERSION!r}"
        )
    commit_sha = manifest.get("commit_sha")
    if not isinstance(commit_sha, str) or not COMMIT_SHA_RE.fullmatch(commit_sha):
        raise ReleaseVerificationError(f"Invalid commit_sha in manifest: {commit_sha!r}")
    py_ver = manifest.get("python_version")
    if not isinstance(py_ver, str) or not py_ver.strip():
        raise ReleaseVerificationError("Missing python_version in manifest")
    deps = manifest.get("dependencies")
    if not isinstance(deps, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v for k, v in deps.items()
    ):
        raise ReleaseVerificationError("Invalid dependencies mapping in manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ReleaseVerificationError("Manifest files mapping must be a non-empty object")
    for rel, meta in files.items():
        validate_relpath(rel)
        if not isinstance(meta, dict):
            raise ReleaseVerificationError(f"Invalid metadata for file {rel!r}")
        digest = meta.get("sha256")
        size = meta.get("size")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ReleaseVerificationError(f"Invalid sha256 for file {rel!r}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ReleaseVerificationError(f"Invalid byte size for file {rel!r}")

    canonical_sha = manifest.get("canonical_sha256")
    rid = manifest.get("release_id")
    if not isinstance(canonical_sha, str) or not SHA256_RE.fullmatch(canonical_sha):
        raise ReleaseVerificationError("Invalid canonical_sha256 in manifest")
    if not isinstance(rid, str):
        raise ReleaseVerificationError("Missing release_id in manifest")
    validate_release_id(rid)

    expected_rid, expected_canonical = compute_release_id(
        schema=manifest["schema"],
        commit_sha=commit_sha,
        python_version=py_ver,
        dependencies=deps,
        files=files,
    )
    if canonical_sha != expected_canonical or rid != expected_rid:
        raise ReleaseVerificationError(
            f"Canonical release_id mismatch: manifest has {rid!r}, expected {expected_rid!r}"
        )
    return manifest


def verify_environment(
    manifest: Mapping[str, Any],
    *,
    python_version: Optional[str] = None,
    installed_packages: Optional[Mapping[str, str]] = None,
    allow_missing_heavy: bool = False,
) -> Dict[str, Any]:
    """Verify read-only that current Python and dependencies match pinned manifest versions."""
    if not isinstance(manifest, Mapping):
        raise EnvironmentMismatchError("Manifest must be a mapping")
    if manifest.get("schema") != SCHEMA_VERSION:
        raise EnvironmentMismatchError(
            f"Incompatible release schema {manifest.get('schema')!r}; expected {SCHEMA_VERSION!r}"
        )
    expected_py = manifest.get("python_version")
    if not isinstance(expected_py, str) or not expected_py.strip():
        raise EnvironmentMismatchError("Manifest missing pinned python_version")
    actual_py = python_version if python_version is not None else platform.python_version()
    if actual_py != expected_py:
        raise EnvironmentMismatchError(
            f"Python version mismatch: running {actual_py!r}, release requires {expected_py!r}"
        )

    deps = manifest.get("dependencies")
    if not isinstance(deps, Mapping):
        raise EnvironmentMismatchError("Manifest missing pinned dependencies")

    mismatches: List[str] = []
    for pkg, expected_ver in sorted(deps.items()):
        if installed_packages is not None:
            actual_ver = _lookup_installed_version(pkg, installed_packages)
        else:
            try:
                actual_ver = importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                actual_ver = None
        if actual_ver is None:
            if allow_missing_heavy and AGENT_DEPENDENCY_PINS.get(pkg) == expected_ver:
                continue  # The controller and lightweight lanes can load this release. Heavy adapters check their own pins.
            mismatches.append(f"{pkg}: missing (requires {expected_ver})")
        elif actual_ver != expected_ver:
            mismatches.append(f"{pkg}: {actual_ver} != {expected_ver}")

    if mismatches:
        raise EnvironmentMismatchError("Dependency version mismatch: " + "; ".join(mismatches))

    return {
        "ok": True,
        "python_version": actual_py,
        "dependencies": {str(k): str(v) for k, v in sorted(deps.items())},
    }


def _assert_tree_clean(release_root: Path, expected_files: Mapping[str, Any], *, allow_pycache: bool) -> None:
    resolved_root = release_root.resolve(strict=True)
    seen_files: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(release_root, topdown=True, followlinks=False):
        cur = Path(dirpath)
        assert_no_reparse_point(cur)
        for dname in list(dirnames):
            dpath = cur / dname
            assert_no_reparse_point(dpath)
            if dname == "__pycache__":
                if not allow_pycache:
                    raise ReleaseVerificationError(f"Unexpected __pycache__ directory in {release_root}")
                continue
            rel_dir = dpath.relative_to(release_root).as_posix()
            if rel_dir.split("/")[0].lower() in FORBIDDEN_DIR_SEGMENTS:
                raise ReleaseVerificationError(f"Forbidden directory inside release: {rel_dir}")
        for fname in filenames:
            fpath = cur / fname
            assert_no_reparse_point(fpath)
            if not fpath.is_file():
                raise ReleaseVerificationError(f"Non-regular file inside release: {fpath}")
            resolved_file = fpath.resolve(strict=True)
            try:
                resolved_file.relative_to(resolved_root)
            except ValueError as exc:
                raise ReleaseVerificationError(f"Path escapes release root: {fpath}") from exc

            rel = fpath.relative_to(release_root).as_posix()
            if rel == MANIFEST_FILENAME:
                continue
            if allow_pycache and "__pycache__" in fpath.relative_to(release_root).parts:
                if fpath.suffix != ".pyc":
                    raise ReleaseVerificationError(f"Unexpected non-.pyc file in __pycache__: {rel}")
                continue
            validate_relpath(rel)
            if rel not in expected_files:
                raise ReleaseVerificationError(f"Unexpected extra file in release: {rel}")
            seen_files.add(rel)

    missing = sorted(set(expected_files) - seen_files)
    if missing:
        raise ReleaseVerificationError("Missing file(s) in release: " + ", ".join(missing))


def verify(
    release_root: Path | str,
    release_id: Optional[str] = None,
    *,
    check_environment: bool = False,
    allow_pycache: bool = True,
) -> Dict[str, Any]:
    """Verify an extracted immutable release directory and return its manifest dict.

    Throws ReleaseVerificationError (or EnvironmentMismatchError when check_environment=True)
    on any missing/corrupt/extra file, symlink/junction, schema mismatch, or release_id mismatch.
    """
    root = Path(release_root)
    if not root.exists() or not root.is_dir():
        raise ReleaseVerificationError(f"Release directory does not exist: {root}")
    assert_no_reparse_point(root)
    if release_id is not None:
        validate_release_id(release_id)

    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.exists() or not manifest_path.is_file():
        raise ReleaseVerificationError(f"Missing {MANIFEST_FILENAME} in {root}")
    assert_no_reparse_point(manifest_path)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseVerificationError(f"Unreadable {MANIFEST_FILENAME} in {root}: {exc}") from exc

    _validate_manifest_structure(manifest)
    if release_id is not None and manifest["release_id"] != release_id:
        raise ReleaseVerificationError(
            f"Release ID mismatch: expected {release_id!r}, found {manifest['release_id']!r}"
        )

    files_meta = manifest["files"]
    _assert_tree_clean(root, files_meta, allow_pycache=allow_pycache)

    for rel, meta in sorted(files_meta.items()):
        target = root / rel
        actual_size = target.stat().st_size
        if actual_size != meta["size"]:
            raise ReleaseVerificationError(
                f"Byte size mismatch for {rel}: got {actual_size}, expected {meta['size']}"
            )
        actual_sha = sha256_file(target)
        if actual_sha != meta["sha256"]:
            raise ReleaseVerificationError(
                f"SHA256 mismatch for {rel}: got {actual_sha}, expected {meta['sha256']}"
            )

    if check_environment:
        verify_environment(manifest, allow_missing_heavy=True)

    return manifest


def _read_expected_archive_sha256(zip_path: Path, expected_archive_sha256: Optional[str], require: bool) -> Optional[str]:
    if expected_archive_sha256 is not None:
        cleaned = expected_archive_sha256.strip().lower()
        if not SHA256_RE.fullmatch(cleaned):
            raise ReleaseVerificationError(f"Invalid expected_archive_sha256: {expected_archive_sha256!r}")
        return cleaned
    sidecar = zip_path.with_name(zip_path.name + ".sha256")
    if sidecar.exists():
        assert_no_reparse_point(sidecar)
        first_token = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
        if not SHA256_RE.fullmatch(first_token):
            raise ReleaseVerificationError(f"Malformed archive checksum sidecar: {sidecar}")
        return first_token
    if require:
        raise ReleaseVerificationError(f"Archive SHA256 required but missing for {zip_path}")
    return None


def _validate_zip_info(info: zipfile.ZipInfo) -> str:
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0o120000 or (unix_mode != 0 and unix_mode != 0o100000):
        raise ReleaseVerificationError(f"Unsafe ZIP member type ({oct(unix_mode)}): {info.filename!r}")
    if info.external_attr & FILE_ATTRIBUTE_REPARSE_POINT:
        raise ReleaseVerificationError(f"ZIP member has Windows reparse attribute: {info.filename!r}")
    if info.is_dir():
        raise ReleaseVerificationError(f"Unexpected directory entry in ZIP: {info.filename!r}")
    if info.filename == MANIFEST_FILENAME:
        return MANIFEST_FILENAME
    return validate_relpath(info.filename)


def _assert_safe_install_base(install_root: Path) -> Path:
    install_root.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_point(install_root)
    releases_dir = install_root / RELEASES_DIRNAME
    releases_dir.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_point(releases_dir)
    return releases_dir


def install_release(
    zip_path: Path | str,
    install_root: Path | str,
    *,
    expected_archive_sha256: Optional[str] = None,
    require_archive_sha256: bool = False,
) -> Dict[str, Any]:
    """Install a release ZIP atomically and idempotently into <install_root>/releases/<release_id>."""
    archive = Path(zip_path)
    root = Path(install_root)
    if not archive.is_file():
        raise ReleaseVerificationError(f"Release archive not found: {archive}")
    assert_no_reparse_point(archive)

    want_sha = _read_expected_archive_sha256(archive, expected_archive_sha256, require_archive_sha256)
    actual_archive_sha = sha256_file(archive)
    if want_sha is not None and actual_archive_sha != want_sha:
        raise ReleaseVerificationError(
            f"Outer archive SHA256 mismatch: got {actual_archive_sha}, expected {want_sha}"
        )

    releases_dir = _assert_safe_install_base(root)

    with zipfile.ZipFile(archive, "r") as zf:
        infos = zf.infolist()
        seen_names: set[str] = set()
        info_by_name: Dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            safe_name = _validate_zip_info(info)
            if safe_name in seen_names:
                raise ReleaseVerificationError(f"Duplicate ZIP entry: {safe_name}")
            seen_names.add(safe_name)
            info_by_name[safe_name] = info

        if MANIFEST_FILENAME not in info_by_name:
            raise ReleaseVerificationError(f"Archive missing {MANIFEST_FILENAME}")
        manifest_raw = zf.read(info_by_name[MANIFEST_FILENAME])
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ReleaseVerificationError(f"Invalid {MANIFEST_FILENAME} in archive: {exc}") from exc
        _validate_manifest_structure(manifest)

        files_meta = manifest["files"]
        payload_entries = seen_names - {MANIFEST_FILENAME}
        if payload_entries != set(files_meta):
            extra = sorted(payload_entries - set(files_meta))
            missing = sorted(set(files_meta) - payload_entries)
            raise ReleaseVerificationError(
                f"Archive entries mismatch manifest (extra={extra}, missing={missing})"
            )

        release_id = manifest["release_id"]
        target_dir = releases_dir / release_id
        if target_dir.exists():
            existing_manifest = verify(target_dir, release_id=release_id, allow_pycache=True)
            return {
                "status": "already_installed",
                "release_id": release_id,
                "release_root": str(target_dir),
                "archive_sha256": actual_archive_sha,
                "manifest": existing_manifest,
            }

        staging_dir = releases_dir / f".staging-{release_id}-{os.getpid()}-{secrets.token_hex(4)}"
        staging_dir.mkdir(parents=False, exist_ok=False)
        try:
            manifest_dest = staging_dir / MANIFEST_FILENAME
            atomic_write(manifest_dest, manifest_raw)
            for rel, meta in sorted(files_meta.items()):
                info = info_by_name[rel]
                dest = staging_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                max_bytes = int(meta["size"])
                hasher = hashlib.sha256()
                written = 0
                with zf.open(info, "r") as src, dest.open("wb") as dst:
                    while True:
                        chunk = src.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > max_bytes:
                            raise ReleaseVerificationError(f"Archive entry {rel} exceeds declared size {max_bytes}")
                        hasher.update(chunk)
                        dst.write(chunk)
                    dst.flush()
                    os.fsync(dst.fileno())
                if written != max_bytes or hasher.hexdigest() != meta["sha256"]:
                    raise ReleaseVerificationError(f"Archive entry {rel} failed byte hash check during extraction")

            verify(staging_dir, release_id=release_id, allow_pycache=False)

            try:
                os.replace(staging_dir, target_dir)
            except OSError:
                if target_dir.exists():
                    existing_manifest = verify(target_dir, release_id=release_id, allow_pycache=True)
                    return {
                        "status": "already_installed",
                        "release_id": release_id,
                        "release_root": str(target_dir),
                        "archive_sha256": actual_archive_sha,
                        "manifest": existing_manifest,
                    }
                raise
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    return {
        "status": "installed",
        "release_id": release_id,
        "release_root": str(target_dir),
        "archive_sha256": actual_archive_sha,
        "manifest": manifest,
    }


def release_dir_for_id(install_root: Path | str, release_id: str) -> Path:
    rid = validate_release_id(release_id)
    return Path(install_root) / RELEASES_DIRNAME / rid


def read_current_pointer(install_root: Path | str) -> Optional[Dict[str, Any]]:
    """Read current.json pointer safely; returns None when absent."""
    pointer_path = Path(install_root) / CURRENT_POINTER_FILENAME
    if not pointer_path.exists():
        return None
    assert_no_reparse_point(pointer_path)
    try:
        data = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseVerificationError(f"Unreadable {CURRENT_POINTER_FILENAME}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != POINTER_SCHEMA_VERSION:
        raise ReleaseVerificationError(f"Invalid {CURRENT_POINTER_FILENAME} schema")
    return data


def _write_pointer(
    install_root: Path,
    *,
    new_release_id: str,
    previous_release_id: Optional[str],
    history: List[str],
    action: str,
    role: Optional[str],
) -> Dict[str, Any]:
    if role is not None and role not in VALID_ROLES:
        raise ReleaseError(f"Invalid role {role!r}; expected one of {VALID_ROLES}")
    pointer: Dict[str, Any] = {
        "schema": POINTER_SCHEMA_VERSION,
        "release_id": new_release_id,
        "previous_release_id": previous_release_id,
        "history": history[-20:],
        "activated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "action": action,
        "role": role,
    }
    _atomic_write_text(
        install_root / CURRENT_POINTER_FILENAME,
        json.dumps(pointer, indent=2, sort_keys=True) + "\n",
    )
    return pointer


def activate_release(
    install_root: Path | str,
    release_id: str,
    *,
    role: Optional[str] = None,
    check_environment: bool = False,
) -> Dict[str, Any]:
    """Verify release_id and atomically advance current.json pointer to it."""
    root = Path(install_root)
    _assert_safe_install_base(root)
    rid = validate_release_id(release_id)
    target_dir = release_dir_for_id(root, rid)
    verify(target_dir, release_id=rid, check_environment=check_environment)

    existing = read_current_pointer(root)
    prev_id: Optional[str] = None
    history: List[str] = []
    if existing:
        history = [str(x) for x in existing.get("history", []) if isinstance(x, str)]
        cur_id = existing.get("release_id")
        if isinstance(cur_id, str) and cur_id != rid:
            prev_id = cur_id
        else:
            prev_id = existing.get("previous_release_id")
    if not history or history[-1] != rid:
        history.append(rid)

    return _write_pointer(
        root,
        new_release_id=rid,
        previous_release_id=prev_id,
        history=history,
        action="activate",
        role=role,
    )


def rollback_release(
    install_root: Path | str,
    *,
    target_release_id: Optional[str] = None,
    role: Optional[str] = None,
    check_environment: bool = False,
) -> Dict[str, Any]:
    """Verify target/previous release and atomically roll back current.json pointer."""
    root = Path(install_root)
    _assert_safe_install_base(root)
    existing = read_current_pointer(root)
    if not existing:
        raise ReleaseError("No active release pointer exists to roll back from")
    current_id = existing.get("release_id")
    history = [str(x) for x in existing.get("history", []) if isinstance(x, str)]

    chosen = target_release_id or existing.get("previous_release_id")
    if not chosen:
        for candidate in reversed(history):
            if candidate != current_id:
                chosen = candidate
                break
    if not isinstance(chosen, str) or not chosen:
        raise ReleaseError("No previous release available for rollback")

    rid = validate_release_id(chosen)
    if rid == current_id:
        raise ReleaseError(f"Rollback target {rid!r} is already active")
    target_dir = release_dir_for_id(root, rid)
    verify(target_dir, release_id=rid, check_environment=check_environment)

    if not history or history[-1] != rid:
        history.append(rid)
    return _write_pointer(
        root,
        new_release_id=rid,
        previous_release_id=current_id if isinstance(current_id, str) else None,
        history=history,
        action="rollback",
        role=role,
    )


def resolve_task_release(
    install_root: Path | str,
    task: Optional[Mapping[str, Any]] = None,
    *,
    task_id: Optional[str] = None,
    release_id: Optional[str] = None,
    check_environment: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Resolve and verify the exact immutable release directory for an active task.

    Strictly derives release_root from the task's release_id; never consults
    current.json or any live/dev checkout path.
    """
    tid = task_id
    rid = release_id
    if task is not None:
        if not isinstance(task, Mapping):
            raise ReleaseVerificationError("task must be a mapping when provided")
        tid = tid or task.get("task_id") or task.get("id")
        rid = rid or task.get("release_id")
        if not rid and isinstance(task.get("release"), Mapping):
            rid = task["release"].get("release_id")

    if not isinstance(tid, str) or not tid.strip():
        raise ReleaseVerificationError("Active task missing non-empty task_id")
    if not isinstance(rid, str) or not rid.strip():
        raise ReleaseVerificationError(f"Task {tid!r} missing pinned release_id")

    validated_rid = validate_release_id(rid.strip())
    release_root = release_dir_for_id(install_root, validated_rid)
    manifest = verify(release_root, release_id=validated_rid, check_environment=check_environment)
    return release_root, manifest


ROLE_SPECS: Dict[str, Dict[str, Any]] = {
    role: {
        "summary": {
            "controller": "Build and verify a release from committed source.",
            "worker_local": "Run a configured local worker lane.",
            "pool_lead": "Approve workers and coordinate leases.",
            "worker_peer": "Run leases from a verified remote coordinator.",
        }[role],
        "hardware": "Use a machine and Python environment you control.",
        "cpu_policy": "Use the worker profile provisioned for this machine.",
        "prereqs": ["Set OTE_WORKER_COORDINATORS for remote enrollment."],
        "commands": (
            "python -m workers.release build --repo . --out-dir dist",
            "python -m workers.release verify --release-root <release> --check-env",
        ),
    }
    for role in VALID_ROLES
}


def role_help(role: str) -> Dict[str, Any]:
    key = role.strip().lower()
    if key not in ROLE_SPECS:
        raise ReleaseError(f"Unknown role {role!r}; expected one of {VALID_ROLES}")
    return {"role": key, **ROLE_SPECS[key]}


def format_role_help(role: str) -> str:
    spec = role_help(role)
    lines = [
        f"Role: {spec['role']}",
        f"  Summary:    {spec['summary']}",
        f"  Hardware:   {spec['hardware']}",
        f"  CPU policy: {spec['cpu_policy']}",
        "  Prerequisites (user action, never auto-modified):",
        *[f"    - {item}" for item in spec["prereqs"]],
        "  Example commands:",
        *[f"    {cmd}" for cmd in spec["commands"]],
    ]
    return "\n".join(lines)


def _load_json_arg(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="portable pinned worker release builder and verifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a portable pinned release ZIP from Git blobs")
    p_build.add_argument("--repo", required=True)
    p_build.add_argument("--out-dir", required=True)
    p_build.add_argument("--commit", default="HEAD")
    p_build.add_argument("--allowlist-json")
    p_build.add_argument("--extra-allowlist-json")
    p_build.add_argument("--deps-json")
    p_build.add_argument("--python-version")
    p_build.add_argument("--zip-name")
    p_build.add_argument("--rustc", help="Build optional replay DLL using the installed pinned Rust compiler")
    p_build.add_argument("--json", action="store_true")

    p_install = sub.add_parser("install", help="Verify outer ZIP SHA256 and install atomically")
    p_install.add_argument("--zip", required=True)
    p_install.add_argument("--install-root", required=True)
    p_install.add_argument("--archive-sha256")
    p_install.add_argument("--require-archive-sha256", action="store_true")
    p_install.add_argument("--json", action="store_true")

    p_verify = sub.add_parser("verify", help="Verify an installed immutable release directory")
    p_verify.add_argument("--release-root", required=True)
    p_verify.add_argument("--release-id")
    p_verify.add_argument("--check-env", action="store_true")
    p_verify.add_argument("--json", action="store_true")

    p_venv = sub.add_parser("verify-env", help="Read-only verification of pinned Python/dependency versions")
    grp = p_venv.add_mutually_exclusive_group(required=True)
    grp.add_argument("--release-root")
    grp.add_argument("--manifest")
    p_venv.add_argument("--json", action="store_true")

    p_act = sub.add_parser("activate", help="Verify release and atomically update current.json pointer")
    p_act.add_argument("--install-root", required=True)
    p_act.add_argument("--release-id", required=True)
    p_act.add_argument("--role")
    p_act.add_argument("--check-env", action="store_true")
    p_act.add_argument("--json", action="store_true")

    p_rb = sub.add_parser("rollback", help="Verify and atomically roll back current.json pointer")
    p_rb.add_argument("--install-root", required=True)
    p_rb.add_argument("--release-id")
    p_rb.add_argument("--role")
    p_rb.add_argument("--check-env", action="store_true")
    p_rb.add_argument("--json", action="store_true")

    p_task = sub.add_parser("resolve-task", help="Resolve and verify release from task_id + release_id")
    p_task.add_argument("--install-root", required=True)
    p_task.add_argument("--task-id", required=True)
    p_task.add_argument("--release-id", required=True)
    p_task.add_argument("--check-env", action="store_true")
    p_task.add_argument("--json", action="store_true")

    p_status = sub.add_parser("status", help="Show installed releases and current.json pointer")
    p_status.add_argument("--install-root", required=True)
    p_status.add_argument("--json", action="store_true")

    p_help = sub.add_parser("role-help", help="Show runtime & prerequisite help for a machine role")
    p_help.add_argument("--role", default="controller", choices=VALID_ROLES)
    p_help.add_argument("--json", action="store_true")

    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        if args.cmd == "build":
            res = build_release(
                args.repo,
                args.out_dir,
                commit=args.commit,
                allowlist=_load_json_arg(args.allowlist_json) if args.allowlist_json else None,
                extra_allowlist=_load_json_arg(args.extra_allowlist_json) if args.extra_allowlist_json else None,
                dependency_allowlist=_load_json_arg(args.deps_json) if args.deps_json else None,
                python_version=args.python_version,
                zip_name=args.zip_name,
                rustc=args.rustc,
            )
        elif args.cmd == "install":
            res = install_release(
                args.zip,
                args.install_root,
                expected_archive_sha256=args.archive_sha256,
                require_archive_sha256=args.require_archive_sha256,
            )
        elif args.cmd == "verify":
            res = verify(args.release_root, release_id=args.release_id, check_environment=args.check_env)
        elif args.cmd == "verify-env":
            mpath = Path(args.manifest) if args.manifest else Path(args.release_root) / MANIFEST_FILENAME
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            res = verify_environment(manifest)
        elif args.cmd == "activate":
            res = activate_release(args.install_root, args.release_id, role=args.role, check_environment=args.check_env)
        elif args.cmd == "rollback":
            res = rollback_release(
                args.install_root,
                target_release_id=args.release_id,
                role=args.role,
                check_environment=args.check_env,
            )
        elif args.cmd == "resolve-task":
            rpath, manifest = resolve_task_release(
                args.install_root,
                task_id=args.task_id,
                release_id=args.release_id,
                check_environment=args.check_env,
            )
            res = {"task_id": args.task_id, "release_id": manifest["release_id"], "release_root": str(rpath)}
        elif args.cmd == "status":
            root = Path(args.install_root)
            rdir = root / RELEASES_DIRNAME
            installed = sorted(p.name for p in rdir.iterdir() if p.is_dir() and not p.name.startswith(".")) if rdir.is_dir() else []
            res = {"install_root": str(root), "current": read_current_pointer(root), "installed": installed}
        elif args.cmd == "role-help":
            if args.json:
                res = role_help(args.role)
            else:
                print(format_role_help(args.role))
                return 0
        else:
            return 2

        if getattr(args, "json", False):
            print(json.dumps(res, indent=2, sort_keys=True))
        else:
            print(json.dumps(res, sort_keys=True))
        return 0
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
