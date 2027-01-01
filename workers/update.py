"""After an install on the POOL_LEAD the PCs' worker release no longer matches. This builds the matching release and gives it to
them, without anyone's hand: the dashboard's Training watcher calls look() at every look, before it may start a round.

    due:      a shipped file of the installed Engine differs from the release the PCs hold
    waits:    while a round or job runs, or a PC still holds a part
    apply:    in its own process, with the installed code: build from desk/installed, refuse unless every shipped file is
              byte for byte the installed one, install and verify beside the old release, deploy it to Prefect, and only
              then point the worker profile at it. Any failure before that last write leaves the old release in use.
    PCs:      each sees the new release at its next contact (2 s) and changes over by itself (pool_entry). The next round
              waits for the PCs that were online, at most SYNC_S, and then starts with those that are ready.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))

from engine.learning import frozen_round  # noqa: E402
from state import atomic_write  # noqa: E402
from tools.paths import REPLAY_PREFILTER_DLL, WORKER_ALLOWLIST, desk  # noqa: E402
from tools.worker_farm import controller, release as rel, spool as sf  # noqa: E402

STATE = "state/worker_update.json"
SYNC_S = 600     # how long a round's start waits for the PCs after an update
POLL_S = 10      # how often the watcher looks while it waits
RETRY_S = 900     # a failed update is tried again after this, after another install, or by Sync
REPO, INSTALLED = "Trading-Engine", "desk/installed"   # beside the bot folder; the branch every install moves


def _pool(root):
    farm = controller.validated(root)[0]
    return farm if farm and farm["schema"] == controller.POOL_SCHEMA and farm["enabled"] else None


def _files(farm):
    return sf.read(farm["release"] / rel.MANIFEST_FILENAME)["files"]


def due(root, files):
    """The files the PCs hold in another version than this desk."""
    return rel.differing(root, files) + [name for name in WORKER_ALLOWLIST
                                         if name not in files and not name.startswith("documentatie/")]


def blocked(root, farm, files):
    """Why the release may not change now, else None."""
    now = controller._round(root)
    if now:
        return "a training round is running" if str(now.get("dispatch_id")).startswith("full_round") else "a training job is running"
    copy = frozen_round.checkpoint_copy(root)   # also of a round that waits, is paused or stopped, and will go on
    if copy and not (copy / "workers" / "second_check.py").is_file():
        return "an unfinished round has older code that would use the computers' results unchecked"
    if copy and not rel.differing(copy, files, rel.LAUNCH_ONLY):
        return "an unfinished round still needs the version the PCs have"
    if controller._leased(farm["share"], farm["peers"], time.time()):
        return "a computer is still finishing a part"
    return None


def _note(root, **fields):
    sf.save(sf.beneath(root, STATE), {"at": time.time(), **fields})


def _behind(root, farm, waits):
    """The PCs among waits that do not take work on the present release yet."""
    ready = set(controller.eligible(farm["share"], {"release_id": farm["release"].name}, farm["peers"], time.time()))
    return [role for role in waits if role in farm["peers"] and role not in ready]


def look(root, say=print, run=subprocess.run):
    """One look of the Training watcher: True while the next round should wait a little for the PCs."""
    root = Path(root)
    if (farm := _pool(root)) is None:
        return False
    files, state = _files(farm), sf.get(sf.beneath(root, STATE)) or {}
    if stale := due(root, files):
        if blocked(root, farm, files):
            return False
        key = sf.digest({name: rel.sha256_file(root / name) if (root / name).is_file() else None for name in stale})
        tries = state.get("tries", 0) if state.get("state") == "failed" and state.get("key") == key else 0
        if tries >= 2 and time.time() - state["at"] < RETRY_S:
            return False   # said already; a round never waits for a failed update
        online = [role for role, mode in controller.pool_modes(root, farm).items() if mode == "ready"
                  and controller._within(controller._read_beat(farm["share"], role).get("at"), time.time(), controller.READY_AGE)]
        _note(root, state="updating", waits=online)
        say(f"The PCs' worker version is updated now ({len(stale)} files changed).")
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        try:
            done = run([sys.executable, "-I", "-B", str(root / "workers" / "update.py"), "--root", str(root)], cwd=root,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800, creationflags=flags)
            error = (done.stderr.strip().splitlines() or ["no reason given"])[-1] if done.returncode else None
        except (OSError, subprocess.SubprocessError) as failure:
            error = f"{type(failure).__name__}: {failure}"
        if error:
            _note(root, state="failed", key=key, error=error[:300], tries=tries + 1)
            say(f"The PCs' update failed; they keep their old version: {error[:300]}")
            return tries == 0   # a short fault: one more try before a round may start
        farm = _pool(root)
        state = {"state": "syncing", "until": time.time() + SYNC_S, "waits": online}
        _note(root, **state)
    elif state.get("state") == "updating":   # it finished while the dashboard was away
        state = {"state": "syncing", "until": state["at"] + SYNC_S, "waits": state["waits"]}
        _note(root, **state)
    if farm is None or state.get("state") != "syncing":
        return False
    late = _behind(root, farm, state["waits"])
    if late and time.time() < state["until"]:
        return True
    _note(root, state="done", late=late)
    say("The PCs' update is done" + (f"; not ready yet, they join when they are: "
                                     f"{', '.join(controller.pool_name(root, role) for role in late)}." if late else "."))
    return False


def ask(root):
    """The Sync button: the same update at once, or why and until when it must wait."""
    root = Path(root)
    if (farm := _pool(root)) is None:
        return "The workers are paused: press Resume all first."
    files = _files(farm)
    if not due(root, files):
        return "The computers already get the installed version. Their data is checked again now."
    if why := blocked(root, farm, files):
        return f"The update must wait: {why}. It starts by itself as soon as that is done."
    sf.beneath(root, STATE).unlink(missing_ok=True)   # also tries a failed update again
    return f"The update starts now. The computers follow by themselves, usually within {SYNC_S // 60} minutes."


def said(root, farm):
    """For the worker cards: {"text": the update as a whole or None, "pcs": {lane: why this PC gets no work, or None}}."""
    root, files, state = Path(root), _files(farm), sf.get(sf.beneath(root, STATE)) or {}
    stale, now = due(root, files), controller._round(root)
    copy = frozen_round.checkpoint_copy(root) if now else None
    old = bool(copy and rel.differing(copy, files, rel.LAUNCH_ONLY))
    text = None
    why = stale and blocked(root, farm, files)
    if state.get("state") in ("updating", "syncing") and not why:
        text = "The computers are getting the new version."
    elif stale:
        text = (f"New version for the computers: waits, {why}." if why else
                f"The update failed, the old version stays in use: {state['error']}" if state.get("state") == "failed" else
                "New version for the computers: follows at the next look.")
    wrong, pcs = controller.second_check.wrong(root), {}
    for role in farm["peers"]:
        beat = controller._read_beat(farm["share"], role)
        pcs[role] = (
            "No more work in this round: " + (f"its {wrong[role]['part']} differed from the POOL_LEAD." if wrong[role]["part"] else
                                             "the POOL_LEAD could not check any of its parts.") + " All its parts are calculated again."
            if role in wrong else "Older version than this round, so no work. Updates after this round." if old else
            None if beat.get("release") == farm["release"].name else "Getting the new version by itself."
            if controller._within(beat.get("at"), time.time(), controller.READY_AGE) else
            "Gets the new version by itself once it is on.")
    return {"text": text, "pcs": pcs}


def apply(root):
    """Build, check and activate. Raises with the reason; the profile is the last thing written."""
    from tools.worker_farm import prefect_bridge as pb

    root = Path(root)
    farm = _pool(root)
    if farm is None:
        raise ValueError("the worker pool is paused or not set up")
    old = sf.read(farm["release"] / rel.MANIFEST_FILENAME)
    store = farm["release"].parents[1]
    dll = root / REPLAY_PREFILTER_DLL
    with tempfile.TemporaryDirectory(prefix="build-", dir=store) as out:
        built = rel.build_release(desk(root) / REPO, out, commit=INSTALLED, replay_dll=dll if dll.is_file() else None)
        new = built["manifest"]
        if mixed := rel.differing(root, new["files"]):
            raise ValueError(f"{INSTALLED} is not what is installed here: {', '.join(mixed[:5])}")
        if any(new[part] != old[part] for part in ("python_version", "dependencies")):
            raise ValueError("this version needs other Python packages than the computers have")
        done = rel.install_release(built["zip_path"], store, expected_archive_sha256=built["archive_sha256"])
    target, name = Path(done["release_root"]), done["release_id"]
    rel.verify(target, name, check_environment=True)
    # A deployment of its own name: nothing can start it before the profile names this release.
    pb.deploy({**pb.coordinator(name), "release_dir": target}, pb.ENGINE_QUEUE, True)
    profile = sf.beneath(root, controller.PROFILE)
    with sf.locked(sf.beneath(root, controller.LANE_LOCK), attempts=1), controller.guard(root):
        if controller.validated(root)[0] != farm:
            raise ValueError("the worker profile changed meanwhile")
        if why := blocked(root, farm, old["files"]):
            raise ValueError(why)
        text = profile.read_text(encoding="utf-8")
        if text.count(farm["release"].name) != 1:
            raise ValueError("the worker profile does not name its release once")
        try:
            rel.activate_release(store, name, role=farm["own"])
            atomic_write(profile, text.replace(farm["release"].name, name))
            if (controller.validated(root)[0] or {}).get("release") != target:
                raise ValueError("the new worker profile was refused")
        except Exception:
            atomic_write(profile, text)
            rel.activate_release(store, farm["release"].name, role=farm["own"])
            raise
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    try:
        print(apply(parser.parse_args(argv).root))
    except Exception as error:  # noqa: BLE001  one plain line for the dashboard; the old release is still in use
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
