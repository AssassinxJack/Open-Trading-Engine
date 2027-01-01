"""Publish one explicitly approved worker release to the desktops. Run by the coordinator on the Worker_local, never by
the scheduler and never for an unapproved code change.

  python -I -B tools/worker_farm/publish.py --spool <spool> --auth <authorization root> --zip <okx-worker-<id>.zip>
         --release-id <id> --sha256 <approved digest> --role pool_lead --role worker_peer --writer <SID> [--writer <SID>...]

It checks the ZIP against the approved digest and release ID (a full install into a scratch folder verifies every
file), checks that each role's folder in the dedicated authorization root (apart from the job spool, provisioned once
by the user) is owned and writable only by the pinned writers and that nothing above that root can be swapped, then
copies the ZIP into the release drop (never over a different file) and writes each role's release.authorization.
Nothing is written unless every check passes for every role. Repeating the same publication changes nothing."""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from state import durable_replace  # noqa: E402
from tools.worker_farm import launcher as ln  # noqa: E402
from tools.worker_farm import release as rel  # noqa: E402
from tools.worker_farm import spool as sf  # noqa: E402


def publish(share, auth_root, zip_path, release_id, sha256, roles, writers, *, trusted=ln.owner_controlled):
    share, auth_root, zip_path, sha256 = Path(share), Path(auth_root), Path(zip_path), sha256.lower()
    if auth_root.is_relative_to(share) or share.is_relative_to(auth_root):
        raise ValueError("The authorization root must be apart from the job spool")
    rel.validate_release_id(release_id)
    if not roles or set(roles) - {"pool_lead", "worker_peer"}:
        raise ValueError("Publish to pool_lead and/or worker_peer only")
    if rel.sha256_file(zip_path) != sha256:
        raise rel.ReleaseVerificationError("The ZIP does not match the approved SHA-256")
    with tempfile.TemporaryDirectory(prefix="b203-check-") as scratch:   # every file, hash and the release ID
        scratch = Path(scratch)
        rel.install_release(zip_path, scratch, expected_archive_sha256=sha256, require_archive_sha256=True)
        rel.verify(rel.release_dir_for_id(scratch, release_id), release_id=release_id)
    folders = {role: sf.beneath(auth_root, role) for role in roles}
    for role, folder in folders.items():   # Never created here: only the user's provisioned folder counts
        if not folder.is_dir() or not trusted(folder, writers, until=auth_root):
            raise PermissionError(f"The {role} authorization folder is not provisioned for the pinned writers only")
    drop = share / ln.DROP / f"okx-worker-{release_id}.zip"
    if drop.exists():
        if rel.sha256_file(drop) != sha256:
            raise FileExistsError("A different ZIP already carries this release ID in the drop")
    else:
        drop.parent.mkdir(parents=True, exist_ok=True)
        part = drop.with_name(drop.name + ".partial")
        shutil.copyfile(zip_path, part)
        if rel.sha256_file(part) != sha256:
            part.unlink(missing_ok=True)
            raise OSError("The copy into the drop is damaged")
        durable_replace(part, drop)
    want = {"schema": sf.SCHEMA, "release_id": release_id, "sha256": sha256}
    written = []
    for role, folder in folders.items():
        target = folder / ln.AUTH
        if sf.get(target) != want:
            sf.save(target, want)   # written inside the protected folder, so it takes its permissions
            written.append(role)
        if not trusted(target, writers, until=auth_root):
            target.unlink(missing_ok=True)
            raise PermissionError(f"The {role} authorization did not keep the pinned permissions; it was removed")
    return {"release_id": release_id, "sha256": sha256, "drop": str(drop), "written": written}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool", required=True, type=Path)
    parser.add_argument("--auth", required=True, type=Path)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--role", action="append", required=True)
    parser.add_argument("--writer", action="append", required=True)
    args = parser.parse_args(argv)
    try:
        print(sf.canonical(publish(args.spool, args.auth, args.zip, args.release_id, args.sha256, args.role, args.writer)))
    except (OSError, ValueError, rel.ReleaseError) as error:
        print(f"publish refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
