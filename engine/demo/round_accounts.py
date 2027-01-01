"""One immutable, paper-only policy publication per completed training round."""

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from engine.core.config import DEFAULTS, EXIT_RULES
from engine.core.state import _sync_directory
from engine.learning.paper_experiments import definition_id
from engine.risk import limits


HOME = Path("logs/paper_lab/round_accounts")


def encoded(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def _account_id(round_id):
    if not isinstance(round_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", round_id):
        raise ValueError("invalid paper round ID")
    return definition_id({"paper_round": round_id})


def manifest_path(root, round_id):
    return Path(root).resolve() / HOME / f"{_account_id(round_id)}.json"


def _frozen_exits(policy):
    from engine.decisions.strategy_selector import exit_recipes
    from engine.learning.outcomes import variants
    from engine.learning.strategy_registry import fits, native

    if not all(fits(action["strategy"], action["allowed_exits"]) for action in policy["actions"]):
        raise ValueError("the round has an incompatible native paper exit")
    exits = {exit_id for action in policy["actions"] for exit_id in action["allowed_exits"]}
    rules = {name: {**DEFAULTS["risk"], **EXIT_RULES[base], **over, "exit_rule": base}
             for name, base, over in variants() if name in exits}
    if own := set(filter(native, exits)):
        rules.update(exit_recipes(own))
    if not exits or rules.keys() != exits:
        raise ValueError("the round has an unsupported paper exit")
    return rules


def read(path):
    """Verify the complete manifest before using either its model or identity."""
    if path.resolve() != path or not re.fullmatch(r"[a-f0-9]{20}\.json", path.name):
        raise ValueError("redirected paper round manifest")
    manifest = json.loads(path.read_bytes())
    if (manifest["schema"] != 1 or manifest["status"] != "completed"
            or manifest["account_id"] != _account_id(manifest["round_id"])
            or path.stem != manifest["account_id"] or manifest["policy"]["round_id"] != manifest["round_id"]
            or manifest["policy_hash"] != digest({k: v for k, v in manifest.items() if k != "policy_hash"})):
        raise ValueError("invalid paper round manifest")
    return manifest


def manifests(root):
    directory = Path(root).resolve() / HOME
    if directory.resolve() != directory:
        raise ValueError("redirected paper round directory")
    return sorted(directory.glob("*.json"))


def publish(root, *, round_id, status, completed_ms, policy, signal_recipe=None, position_limit=None,
            exit_recipes=None, position_shadow=None, exit_shadow=None, exam_label=None, again=None):
    """Commit after authoritative completion. Retry with the original pending receipt on recovery. again: the hash of an engine publication that was lost or damaged, "" when nobody knows it."""
    if status != "completed":
        return None
    from engine.decisions import engine_policy

    target = manifest_path(root, round_id)
    account_id = target.stem
    if target.resolve() != target:
        raise ValueError("redirected paper round manifest")
    limit = DEFAULTS["risk"]["max_positions"] if position_limit is None else position_limit
    one_engine = engine_policy.is_engine(policy)
    if (type(completed_ms) is not int or type(policy.get("cutoff_ms")) is not int
            or not 0 < policy["cutoff_ms"] <= completed_ms or policy.get("round_id") != round_id
            or policy.get("lineage") != "lightgbm" or (not one_engine and not policy.get("model_text"))
            or type(limit) is not int or limit <= 0):
        raise ValueError("invalid completed paper round")
    try:
        old = read(target)
    except FileNotFoundError:
        old = None
    if old is not None:
        if (encoded(old["policy"]) != encoded(policy) or old["completed_ms"] != completed_ms
                or signal_recipe is not None and encoded(old["signal_recipe"]) != encoded(signal_recipe)
                or exit_recipes is not None and encoded(old["exit_recipes"]) != encoded(exit_recipes)
                or position_limit is not None and old["position_limit"] != position_limit
                or old.get("position_shadow") != position_shadow or old.get("exit_shadow") != exit_shadow):
            raise ValueError("the round already has a different immutable paper policy")
        return old

    if one_engine:   # its lines carry their own entry, stop and exit; there is no recipe beside them
        engine_policy.load(policy)
        label = f"Engine round {round_id}"
        made = {"schema": 1, "status": status, "round_id": round_id, "account_id": account_id, "account": f"{label} · {exam_label}" if exam_label else label,
                "completed_ms": completed_ms, "policy": policy, "position_limit": limits.MAX_OPEN if position_limit is None else limit,
                "signal_recipe": {}, "exit_recipes": {}}
        if again is not None:   # it was there before: retain the original position limit, if any
            made = next((one for one in ({**made, "position_limit": n} for n in (limits.MAX_OPEN, 3)) if digest(one) == again), None)
            if made is None:
                raise ValueError("the publication can not be made again: nobody knows its position limit and label any more")
        return _write(target, made)
    from engine.decisions.strategy_selector import load_round
    from engine.learning import outcomes
    from engine.learning.strategy_registry import native
    from engine.strategies.compass_signals import VERSION

    load_round(policy)  # Reject a snapshot Demo cannot instantiate.
    if signal_recipe is None:
        analyst = {**DEFAULTS["analyst"], "min_score": outcomes.tm.TRAIN_MIN_SCORE}
        signal_recipe = {"analyst": asdict(outcomes.tm.AnalystConfig(**analyst)),
                         "window": outcomes.bt.WINDOW, "cost_bps": outcomes.COST}
    outcomes.tm.AnalystConfig(**signal_recipe["analyst"])
    if (type(signal_recipe["window"]) is not int or signal_recipe["window"] < 60
            or not math.isfinite(signal_recipe["cost_bps"]) or signal_recipe["cost_bps"] < 0
            or signal_recipe.get("entry_contract") not in (None, VERSION)):
        raise ValueError("invalid frozen signal recipe")
    approved = _frozen_exits(policy)
    if exit_recipes is None:
        exit_recipes = approved
    elif (exit_recipes.keys() != approved.keys()
          or any((recipe != approved[name] if native(name) else recipe.get("exit_rule") != approved[name]["exit_rule"])
                 for name, recipe in exit_recipes.items())):
        raise ValueError("the round has an unsupported paper exit recipe")
    manifest = {"schema": 1, "status": status, "round_id": round_id, "account_id": account_id,
                "account": f"Experimental round {round_id}", "completed_ms": completed_ms,
                "policy": policy, "position_limit": limit, "signal_recipe": signal_recipe,
                "exit_recipes": exit_recipes}
    if position_shadow is not None:
        from engine.learning.compass_position_round import load_shadow

        load_shadow(position_shadow)
        manifest["position_shadow"] = position_shadow
    if exit_shadow is not None:
        from engine.learning.compass_exit_round import validated

        validated(exit_shadow)
        manifest["exit_shadow"] = exit_shadow
    return _write(target, manifest)


def _write(target, manifest):
    manifest["policy_hash"] = digest(manifest)
    data = encoded(manifest) + b"\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".new", delete=False) as file:
        draft = Path(file.name)
    try:
        with draft.open("wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(draft, target)  # Atomic create without replacing an earlier round publication.
            _sync_directory(target.parent)
        except FileExistsError:
            if encoded(read(target)) + b"\n" != data:
                raise ValueError("the round already has a different immutable paper policy")
    finally:
        draft.unlink(missing_ok=True)
    return read(target)
