"""Saved models for owner-confirmed Live selection."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re
import time

from config import ConfigError, STRATEGY_CHOICES
from tools import live_copy


def _safe(relative):
    return all(not re.search(r"key|secret|token|api|settings", part, re.I) for part in relative.parts)


def profile(config):
    """The configured Live envelope, with a fingerprint and a small display projection."""
    fields = ("analyst", "executor", "filter", "filter_scan", "instrument", "models", "risk", "scanner", "opposite_close", "runtime")
    pinned = {name: config.get(name) for name in fields}
    return {"account": "Configured Live account", "exit_rule": config["risk"]["exit_rule"],
            "leverage": config["instrument"]["leverage"], "entry": config["executor"].get("entry") or "market",
            "opposite": bool(config.get("opposite_close")),
            "strategies": list(config["analyst"]["strategies"]),
            "multi_market": bool(config["runtime"].get("multi_market")), "fingerprint": live_copy._digest(pinned),
            "compass_fingerprint": live_copy._digest({**pinned, "sizing": config.get("sizing")}),
            "max_positions": max(int(config["risk"].get("max_positions") or 1), 1),
            "stop_limit": min(config["risk"]["initial_stop_pct"], config["risk"].get("first_stop_cap_pct") or 1)}   # as executor.py refuses a wider one


def review_profile(live_profile, kind):
    profile = {k: v for k, v in live_profile.items() if k not in ("compass_fingerprint", "max_positions")
               and (kind == "compass" or k != "stop_limit")}
    if kind == "compass" and "compass_fingerprint" in live_profile:
        profile["fingerprint"] = live_profile["compass_fingerprint"]
    return profile


def _artifacts(root, relative):
    paths = (Path(relative), Path(relative).with_suffix(".json"))
    parts = paths[0].parts
    if paths[0].is_absolute() or parts[:1] != ("models",) or ".." in parts or not _safe(paths[0]):
        raise ConfigError("Invalid model location.")
    if paths[0].suffix != ".txt":
        raise ConfigError("This artifact has no approved Live entry-veto adapter.")
    if parts[1:2] == ("demo_selectors",):
        raise ConfigError("This model is part of a frozen Demo selector. Review its exact variant through Put on Live.")
    if len(parts) == 4 and parts[1] == "b406" and parts[3] == "entry.txt":
        from engine.learning import learned_loop

        folder = root / paths[0].parent
        if folder.resolve() != folder or any((folder / f).resolve() != folder / f
                                             for f in (*learned_loop.ARTIFACTS, "bundle.json")):
            raise ConfigError("The bundle contains a redirected artifact.")
        if not learned_loop.verify_bundle(root, parts[2]).get("entry_only"):
            raise ConfigError("This bundle includes learned exits and uses the separate exact Demo approval flow.")
    elif not paths[0].name.startswith("lightgbm_"):
        raise ConfigError("This artifact has no approved Live entry-veto adapter.")
    def pair():
        return [live_copy._artifact(root, p.as_posix(), role) for p, role in zip(paths, ("model", "metadata"))]

    from state import PROMOTION_JOURNAL, settled_pair

    journal = root / "logs/training" / PROMOTION_JOURNAL
    if len(parts) == 2 and parts[1].startswith("lightgbm_all_") and journal.is_file():
        if journal.resolve() != journal or any((root / p).resolve() != root / p for p in paths):
            raise ConfigError("The model or its publication journal is redirected.")
        try:
            artifacts = settled_pair(pair, root / paths[0], journal, tries=1)
        except LookupError as error:
            raise ConfigError("The model publication is changing. Refresh Saved models.") from error
    else:
        artifacts = pair()
    if any(a["status"] != "verified" for a in artifacts):
        raise ConfigError("The model or its metadata is missing, redirected, or changing.")
    if len(parts) == 4 and parts[1] == "demo-pins":
        raw = ":".join(a["sha256"] for a in artifacts).encode("ascii")
        if hashlib.sha256(raw).hexdigest() != parts[2]:
            raise ConfigError("The saved Demo model differs from its immutable pin.")
    return artifacts


@lru_cache(maxsize=8)
def _load(root, relative, hashes):
    """Load exactly the artifact bytes used for the identity shown to the user."""
    import assist
    import lightgbm

    path = root / relative
    binary, sidecar = path.read_bytes(), path.with_suffix(".json").read_bytes()
    if tuple(hashlib.sha256(raw).hexdigest() for raw in (binary, sidecar)) != hashes:
        raise ConfigError("The model changed during validation. Refresh Saved models.")
    meta = json.loads(sidecar)
    features, strategies = meta["features"], meta["strategies"]
    if (not isinstance(features, list) or not assist.one_model_inputs_match(features)
            or not isinstance(strategies, list) or any(not isinstance(s, str) for s in strategies)
            or len(set(strategies)) != len(strategies)):
        raise ConfigError("The saved inputs or strategy encoding do not match the Live entry veto.")
    if not any(s in STRATEGY_CHOICES for s in strategies):
        raise ConfigError("The model has no strategy supported by the Live entry veto.")
    model_text = binary.decode("utf-8")
    if not any(line.split()[:1] == ["objective=regression"] for line in model_text.split("\n", 16)[:16]):
        raise ConfigError("The model does not predict the net basis points required by the Live entry veto.")
    booster = lightgbm.Booster(model_str=model_text)
    if booster.feature_name() != features:
        raise ConfigError("The booster inputs differ from its saved metadata.")
    return (booster, tuple(strategies), path.name, "lgb"), bool(meta.get("uses_timesfm"))


def rejected(root, ident):
    """Why Training rejected this model, None when it did not. Training moves a rejected model into models/afgevallen. The
    list, the choice, a restored choice and Start all come through here ."""
    from engine.learning import model_register

    path, home = (Path(root) / ident).resolve(), (Path(root) / "models" / "afgevallen").resolve()
    if not path.is_relative_to(home):
        return None
    return "Rejected in training: " + model_register.test_of("afgevallen", model_register._meta(path)).replace("massa", "the crowd rule") + "."


@lru_cache(maxsize=64)
def _round_research(path, _stamp):
    """The round's own research mark. Its receipt is large, so it is read once per change."""
    return json.loads(path.read_bytes()).get("research")


def _compass(root, ident, profile, month=None):
    """A round's publication as the list, the choice, a restored choice and Start all read it. A research round may go on
    Live too: only the user decides that. The model and the round's receipts must agree on the mark, and a receipt that
    cannot be read refuses. Rounds from before the mark have none, also when their folder is gone."""
    from engine.decisions import compass_live

    pick, loaded = compass_live.resolve(root, ident, profile, month)
    saved = loaded[0]
    marks, folder = [saved["policy"].get("research")], root / "logs" / "training" / "compass" / saved["round_id"]
    for name in ("strategies.json", "round.json"):
        try:
            stat = (folder / name).stat()
            marks.append(_round_research(folder / name, (stat.st_mtime_ns, stat.st_size)))
        except FileNotFoundError:
            pass
        except (AttributeError, OSError, ValueError, RecursionError) as error:
            raise ConfigError(f"This round's {name} could not be read, so the round could not be verified. It cannot go on Live.") from error
    if any(mark is not None and type(mark) is not bool for mark in marks) or len({bool(mark) for mark in marks}) > 1:
        raise ConfigError("The model and its round's receipts do not agree on whether this was a research round. It cannot go on Live.")
    return pick, loaded


def resolve(root, ident, live_profile, month=None):
    """Resolve a named saved candidate against the same artifact contract used at Live Start. month: of the choice it is compared with (compass_live.resolve)."""
    root = Path(root).resolve()
    if why := rejected(root, ident):
        raise ConfigError(why)
    from engine.decisions import compass_live

    if compass_live.is_publication(ident):
        return _compass(root, ident, review_profile(live_profile, "compass"), month)[0]
    live_profile = review_profile(live_profile, "lgb")
    artifacts = _artifacts(root, ident)
    hashes = tuple(a["sha256"] for a in artifacts)
    try:
        loaded, _ = _load(root, ident, hashes)
    except ConfigError:
        raise
    except Exception as error:
        raise ConfigError(f"The saved LightGBM model could not load ({type(error).__name__}).") from error
    if not live_profile["multi_market"]:
        raise ConfigError("The Live entry veto requires multi-market Live.")
    strategies = [s for s in loaded[1] if s in STRATEGY_CHOICES]
    if live_profile["opposite"] and strategies != live_profile["strategies"]:
        raise ConfigError("This model's strategies would change the configured opposite-signal exit.")
    return {"model": ident, "label": Path(ident).name, "file": ident, "kind": "lgb", "champion": None,
            "version": live_copy._digest(hashes), "artifacts": artifacts, "manual_profile": live_profile,
            "strategies": strategies, "accounts": [live_profile["account"]]}


def load_approved(root, run):
    """Runtime revalidation with no fallback to another model or metadata revision."""
    root = Path(root).resolve()
    from engine.decisions import compass_live

    if compass_live.is_publication(run["model"]):
        checked, loaded = _compass(root, run["model"], run["manual_profile"], run.get("month"))
        if checked != run:
            raise ConfigError("The approved Compass publication changed. Review it again before Live Start.")
        return loaded, False
    checked = resolve(root, run["model"], run["manual_profile"])
    if checked != run:
        raise ConfigError("The approved saved model changed. Review it again before Live Start.")
    return _load(root, run["file"], tuple(a["sha256"] for a in checked["artifacts"]))


def engine_demo_said(root):
    """Keep the account's closed result and the paper bar's loss warnings at the start."""
    variants = live_copy.variants(root)["variants"]
    accounts = live_copy.accounts(Path(root) / "logs" / "paper_lab")
    said = {}
    for row in variants:
        if not (model := row.get("whole_model")):
            continue
        evidence = row["evidence"]["reason"]
        account = accounts.get(row["label"], {})
        closed, money = account.get("realized"), account.get("money")
        if live_copy._number(closed) and live_copy._number(money) and money > 0 and closed >= 0:
            # The paper bar already puts closed losses first, and may also report an open loss.
            if closed > 0:
                result = f"Demo closed trades made {closed / money:.1%}."
            else:
                result = "Demo has no closed trades." if account.get("trades") == 0 else "Demo closed trades broke even."
            evidence = f"{result} {evidence}"
        said[model] = evidence
    return said


def engine_review(root, pick, profile, now_ms, *, policy=None, demo_said=""):
    from engine.decisions import engine_words

    if policy is None:
        checked, loaded = _compass(Path(root).resolve(), pick["model"], review_profile(profile, "compass"), pick.get("month"))
        if checked != pick:
            raise ConfigError("The saved model or Live configuration changed. Review it before Start.")
        policy = loaded[0]["policy"]
    # Current conditions are display data, outside the saved model's identity.
    return engine_words.summary(root, {**pick, "manual_profile": {**pick["manual_profile"], "max_positions": profile["max_positions"]}}, policy, now_ms, demo_said)


def catalog(root, live_profile, *, rounds_only=False):
    from engine.decisions import engine_policy
    from engine.demo import round_accounts
    from engine.learning import learned_loop, model_register

    root, demo_said = Path(root).resolve(), None   # read once, and only for an engine model
    now_ms = int(time.time() * 1000)
    models = root / "models"
    rows = {}
    register = models / "register.json"
    if register.resolve() == register and not rounds_only:
        for item in learned_loop.read(register).get("models") or []:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                path = Path("models") / item["name"]
                if path.parts[:1] == ("models",) and ".." not in path.parts and _safe(path):
                    rows[path.as_posix()] = {"source": str(item.get("role") or "Model register")}
    globs = (*model_register.PLACES, ("candidate", "*.txt"), ("candidate/queue", "**/*.txt"),
             ("demo-pins", "*/*.txt"), ("demo_selectors", "*/*.txt"), ("b406", "*/bundle.json"))
    for folder, pattern in () if rounds_only else globs:
        directory = models / folder
        if directory.resolve() == directory:
            for path in directory.glob(pattern):
                relative = path.relative_to(root)
                if _safe(relative):
                    ident = relative.with_name("entry.txt") if path.name == "bundle.json" else relative
                    rows.setdefault(ident.as_posix(), {"source": folder or "Saved model"})
    for ident, row in rows.items():
        row.update(id=ident, label=Path(ident).name)
        try:
            if live_profile is None:
                raise ConfigError("Live configuration is unavailable.")
            row.update(resolve(root, ident, live_profile))
        except (ConfigError, KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
            row["reason"] = str(error) if isinstance(error, ConfigError) else "The saved model or bundle could not be verified."

    try:
        publications = round_accounts.manifests(root)
    except ValueError:
        publications = []
    if not publications and (root / round_accounts.HOME).resolve() != root / round_accounts.HOME:
        rows["compass"] = {"id": "compass", "label": "Compass rounds", "reason": "The round publication directory is redirected."}
    for path in publications:
        ident = path.relative_to(root).as_posix()
        row = rows[ident] = {"id": ident, "label": path.stem, "source": "Compass"}
        try:
            saved = round_accounts.read(path)
            policy = saved["policy"]
            row.update(label=saved["account"], model_version=policy["model_version"], publication=saved["policy_hash"], accounts=[saved["account"]])
            if engine_policy.is_engine(policy):
                row["engine"] = True
                if live_profile is None:
                    raise ConfigError("Live configuration is unavailable.")
                pick, loaded = _compass(root, ident, review_profile(live_profile, "compass"))
                demo_said = engine_demo_said(root) if demo_said is None else demo_said
                row.update(pick, summary=engine_review(root, pick, live_profile, now_ms, policy=loaded[0]["policy"], demo_said=demo_said.get(ident, "")))
                continue
            row.update(strategies=[a["strategy"] for a in policy["actions"]], exits=sorted(saved["exit_recipes"]))
            if policy.get("research"):
                row["warning"] = "WARNING: this model comes from a research round with estimated costs."
            from engine.learning.lessons import model_said

            row.update(model_said(policy, (live_profile or {}).get("stop_limit")))   # in plain words before LIVE is typed
            if live_profile is None:
                raise ConfigError("Live configuration is unavailable.")
            row.update(resolve(root, ident, live_profile))
        except ConfigError as error:
            row["reason"] = str(error)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            row["reason"] = "The completed Compass publication could not be verified."
    from engine.learning import compass_round, manifest

    home = root / compass_round.HOME
    if home.resolve() == home:
        for path in home.glob("*/policy.json"):
            round_id = path.parent.name
            if not re.fullmatch(r"[a-f0-9]{32}", round_id) or path.resolve() != path:
                continue
            publication = (round_accounts.HOME / f"{round_accounts._account_id(round_id)}.json").as_posix()
            if publication in rows and rows[publication].get("publication"):
                continue
            ident = path.relative_to(root).as_posix()
            row = rows[ident] = {"id": ident, "label": f"Compass round {round_id}", "source": "Compass"}
            try:
                policy = compass_round.read(path)
                body = {k: v for k, v in policy.items() if k != "model_version"}
                if policy["round_id"] != round_id or policy["model_version"] != manifest.digest(body):
                    raise ValueError("unverified snapshot")
                if engine_policy.is_engine(policy):
                    row.update(label=f"Engine round {round_id}", version=policy["model_version"], reason="This model has no Demo account yet, so Live has nothing to follow.")
                    continue
                from engine.learning.lessons import model_said

                row.update(version=policy["model_version"], strategies=[a["strategy"] for a in policy["actions"]],
                           exits=sorted({e for a in policy["actions"] for e in a["allowed_exits"]}), **model_said(policy),
                           reason="No verified completed Compass publication binds this snapshot to its signals and exits.")
            except (AttributeError, OSError, ValueError, TypeError, KeyError):
                row["reason"] = "The saved Compass snapshot could not be verified."
    return [rows[ident] for ident in sorted(rows)]
