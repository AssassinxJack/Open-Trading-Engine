"""Frozen named Training models for Demo's strategy selectors."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from engine.core.state import PROMOTION_JOURNAL, settled_pair


MODEL_FILES = {
    "lightgbm": ("lightgbm_all_{rule}.txt", "lgb"),
}
MODEL_NAMES = ("lightgbm",)   # the selector admits the LightGBM champion only
STRICT_MARGIN_BPS = 400.2870658157773  # Part 1's frozen strict reference arm
GENERATION_HOME = Path("models/demo_selectors")
FORBIDDEN_NAMES = ("key", "secret", "token", "api", "settings", "login")
SHA256 = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class SelectorModel:
    name: str
    rule: str
    strategies: tuple[str, ...] = ()
    reason: str | None = None
    _artifacts: tuple[tuple[str, str], ...] = ()
    _loaded: tuple | None = field(default=None, repr=False, compare=False)
    _score_model: Callable | None = field(default=None, repr=False, compare=False)
    label_cost: str = "fixed"
    label_target: str = "reference_exit"

    @property
    def available(self) -> bool:
        return self._loaded is not None

    @property
    def identity(self) -> dict | None:
        """JSON-ready recipe identity, including the sidecars that encode strategy inputs."""
        if not self.available:
            return None
        result = {
            "model": self.name,
            "rule": self.rule,
            "label_cost": self.label_cost,
            "label_target": self.label_target,
            "strategies": list(self.strategies),
            "artifacts": [{"path": path, "sha256": digest} for path, digest in self._artifacts],
        }
        result["version"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode("utf-8")).hexdigest()
        return result

    def score(self, strategy, inst, sig, c1, inputs=None) -> tuple[float | None, str | None]:
        """Return this frozen model's expected net basis points, or an abstention reason."""
        if not self.available:
            return None, self.reason
        if strategy not in self.strategies:
            return None, f"the model does not know {strategy}"
        try:
            bps, why = self._score_model((self._loaded, None), strategy, inst, sig, c1, inputs)
            if bps is None:
                return None, why or "the model returned no score"
            bps = float(bps)
            if not math.isfinite(bps):
                return None, "the model returned a nonfinite score"
            return bps, None
        except Exception as error:  # noqa: BLE001  one model failure must not stop the other selectors
            return None, f"the model could not score the signal ({type(error).__name__})"


class _SizedBooster:
    """Give Demo's existing scorer the trained width for XGBoost and CatBoost."""

    def __init__(self, booster, width):
        self.booster, self.width = booster, width

    def num_feature(self):
        return self.width

    @property
    def best_iteration(self):
        return getattr(self.booster, "best_iteration", None)

    def predict(self, *args, **kwargs):
        return self.booster.predict(*args, **kwargs)


def _model_shape(loaded, width):
    booster, strategies, artifact, kind = loaded
    if kind == "xgb":
        actual = booster.num_features()
    elif kind == "cat":
        actual = len(booster.feature_names_)
    else:
        actual = booster.num_feature()
    if actual != width:
        raise ValueError("the model and its sidecar disagree on the number of inputs")
    if kind in ("xgb", "cat"):
        booster = _SizedBooster(booster, width)
    return booster, strategies, artifact, kind


def _read_pair(path, side):
    return hashlib.sha256(path.read_bytes()).hexdigest(), side.read_bytes()


def _load_named(name, rule, path, kind, root, load_challenger, score_model, *, pins=None):
    side = path.with_suffix(".json")
    rel = path.relative_to(root).as_posix()
    try:
        before = _read_pair(path, side)
        if pins is not None and (before[0], hashlib.sha256(before[1]).hexdigest()) != pins:
            return SelectorModel(name, rule, reason="the model or sidecar hash does not match the generation")
        # Challenger Training replaces the binary first and publishes the JSON commit marker last.
        if pins is None and name != "lightgbm" and side.stat().st_mtime_ns < path.stat().st_mtime_ns:
            return SelectorModel(name, rule, reason=f"the model sidecar is older than {path.name}")
        metadata = json.loads(before[1])
        if pins is not None and metadata.get("costs", "fixed") != "fixed":
            return SelectorModel(name, rule, reason="the generation model does not use fixed costs")
        features, strategies = metadata.get("features"), metadata.get("strategies")
        if not isinstance(features, list) or not features:
            return SelectorModel(name, rule, reason="the model sidecar names no inputs")
        if (not isinstance(strategies, list) or not strategies
                or any(not isinstance(s, str) or not s for s in strategies)
                or len(set(strategies)) != len(strategies)):
            return SelectorModel(name, rule, reason="the model sidecar has no usable strategy encoding")
        loaded, why = load_challenger({"path": rel, "kind": kind}, root)
        if loaded is None:
            return SelectorModel(name, rule, reason=why or "the model could not be loaded")
        if _read_pair(path, side) != before or tuple(strategies) != loaded[1]:
            return SelectorModel(name, rule, reason="the model files changed during loading")
        loaded = _model_shape(loaded, len(features))
    except FileNotFoundError as error:
        missing = Path(error.filename).name if error.filename else path.name
        return SelectorModel(name, rule, reason=f"missing model artifact {missing}")
    except Exception as error:  # noqa: BLE001  a broken artifact leaves this selector idle
        return SelectorModel(name, rule, reason=f"the model or sidecar could not be read ({type(error).__name__})")
    artifacts = ((rel, before[0]), (side.relative_to(root).as_posix(), hashlib.sha256(before[1]).hexdigest()))
    return SelectorModel(name, rule, tuple(strategies), _artifacts=artifacts, _loaded=loaded, _score_model=score_model,
                         label_cost=str(metadata.get("costs", "fixed")),
                         label_target=str(metadata.get("label_target", "reference_exit")))


def _blend(rule, champion, xgboost, score_model):
    for model in (champion, xgboost):
        if not model.available:
            return SelectorModel("blend", rule, reason=f"{model.name} unavailable ({model.reason})")
    strategies = tuple(s for s in champion.strategies if s in xgboost.strategies)
    if not strategies:
        return SelectorModel("blend", rule, reason="the two models share no supported strategies")
    loaded = (champion._loaded, xgboost._loaded), strategies, "LightGBM + XGBoost", "blend"
    label_cost = champion.label_cost if champion.label_cost == xgboost.label_cost else "mixed"
    label_target = "demo_policy_return" if "demo_policy_return" in (champion.label_target, xgboost.label_target) else "reference_exit"
    return SelectorModel("blend", rule, strategies, _artifacts=champion._artifacts + xgboost._artifacts,
                         _loaded=loaded, _score_model=score_model, label_cost=label_cost, label_target=label_target)


def _published_path(root, relative, directory, suffix):
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("invalid Demo generation path")
    part = Path(relative)
    if (part.anchor or part.parent != directory or part.as_posix() != relative or part.suffix != suffix
            or any(word in name.lower() for name in part.parts for word in FORBIDDEN_NAMES)):
        raise ValueError("invalid Demo generation path")
    path = root / part
    if path.resolve() != path:
        raise ValueError("redirected Demo generation path")
    return path


def read_generation_pin(root):
    path = _published_path(root.resolve(), (GENERATION_HOME / "current.json").as_posix(), GENERATION_HOME, ".json")
    return path.read_bytes()


def _validate_allocation(value, levels=4):
    if levels:
        if not isinstance(value, dict):
            raise ValueError("invalid Demo allocation context")
        for child in value.values():
            _validate_allocation(child, levels - 1)
    elif (not isinstance(value, list) or len(value) != 3 or type(value[0]) is not int or value[0] <= 0
          or any(type(x) not in (int, float) or not math.isfinite(x) for x in value[1:]) or value[2] < 0):
        raise ValueError("invalid Demo allocation statistics")


def parse_generation(raw):
    pin = json.loads(raw)
    if (not isinstance(pin, dict) or type(pin.get("schema")) is not int or pin["schema"] != 1
            or not isinstance(pin.get("version"), str) or not SHA256.fullmatch(pin["version"])
            or type(pin.get("frozen_ms")) is not int or pin["frozen_ms"] <= 0
            or not isinstance(pin.get("models"), dict) or set(pin["models"]) - MODEL_FILES.keys()
            or not isinstance(pin.get("selector"), dict)):
        raise ValueError("invalid Demo generation manifest")
    base_id = pin["selector"].get("base_candidate")
    if not isinstance(base_id, str) or not re.fullmatch(r"[a-f0-9]{20}", base_id):
        raise ValueError("invalid Demo generation base candidate")
    if "allocation" in pin:
        _validate_allocation(pin["allocation"])
    if "loss" in pin:
        loss = pin["loss"]
        if not isinstance(loss, dict) or loss.get("path") != (GENERATION_HOME / pin["version"] / "loss_model.json").as_posix():
            raise ValueError("invalid Demo loss model artifact")
        _artifact_pin(loss, "sha256")
    if "blend_adjustment_bps" in pin:
        offset = pin["blend_adjustment_bps"]
        if type(offset) not in (int, float) or not math.isfinite(offset):
            raise ValueError("invalid Demo blend adjustment")
    return pin


def _artifact_pin(pin, field):
    value = pin.get(field)
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError("invalid Demo generation artifact hash")
    return value


def load_generation_models(root, rule, pin, baseline, *, load_challenger, score_model):
    """Use native loaders for pinned replacements and the in-memory Part 1 models for omitted slots."""
    root = root.resolve()
    directory = GENERATION_HOME / pin["version"]
    models = dict(baseline)
    seen = set()
    for name, spec in pin["models"].items():
        if not isinstance(spec, dict):
            raise ValueError("invalid Demo generation model")
        template, kind = MODEL_FILES[name]
        suffix = Path(template).suffix
        path = _published_path(root, spec.get("path"), directory, suffix)
        side = _published_path(root, path.with_suffix(".json").relative_to(root).as_posix(), directory, ".json")
        if seen.intersection((path, side)):
            raise ValueError("duplicate Demo generation model artifact")
        seen.update((path, side))
        pins = _artifact_pin(spec, "sha256"), _artifact_pin(spec, "sidecar_sha256")
        model = _load_named(name, rule, path, kind, root, load_challenger, score_model, pins=pins)
        if not model.available:
            raise ValueError(model.reason)
        models[name] = model
    return models


def generation_predictor(root, pin, features):
    """Load a pinned B165 predictor with the native candidate's ordered inference inputs."""
    import lightgbm as lgb
    import numpy as np

    root = root.resolve()
    directory = GENERATION_HOME / pin["version"]
    spec = pin["selector"]
    path = _published_path(root, spec.get("path"), directory, ".txt")
    digest = _artifact_pin(spec, "sha256")
    if any(root / model["path"] == path for model in pin["models"].values()):
        raise ValueError("the Demo selector and a scoring model share a file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("the selector hash does not match the generation")
    booster = lgb.Booster(model_str=raw.decode("utf-8").replace("\r\n", "\n"))
    if booster.num_feature() != len(features) or tuple(booster.feature_name()) != tuple(features):
        raise ValueError("the generation selector has different inputs from its base candidate")
    warmed = booster.predict(np.zeros((1, len(features)), dtype=np.float32), num_threads=1)
    if len(warmed) != 1 or not math.isfinite(float(warmed[0])):
        raise ValueError("the generation selector could not score its input contract")
    return booster.predict


def generation_loss_model(root, pin):
    """Verify and decode the portable cause model from the exact published bytes."""
    spec = pin.get("loss")
    if spec is None:
        return None
    directory = GENERATION_HOME / pin["version"]
    path = _published_path(root.resolve(), spec.get("path"), directory, ".json")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _artifact_pin(spec, "sha256"):
        raise ValueError("Demo loss model artifact changed")
    from engine.learning.demo_selector_loss import decode_cause_model

    return decode_cause_model(raw)


def discover_selector_models(models_dir, rule, *, load_challenger, score_model, settle_champion=settled_pair):
    """Read one independent snapshot per named model for Demo's active exit rule."""
    if (not isinstance(rule, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", rule)
            or any(word in rule.lower() for word in FORBIDDEN_NAMES)):
        return {name: SelectorModel(name, rule, reason="invalid model rule") for name in MODEL_NAMES}
    models, result = Path(models_dir), {}
    for name, (template, kind) in MODEL_FILES.items():
        path = models / template.format(rule=rule)
        if name == "lightgbm" and settle_champion is not None:
            journal = models.parent / "logs" / "training" / PROMOTION_JOURNAL
            try:
                result[name] = settle_champion(
                    lambda: _load_named(name, rule, path, kind, models.parent, load_challenger, score_model),
                    path, journal,
                )
            except (LookupError, OSError):
                result[name] = SelectorModel(name, rule, reason="the champion promotion could not be verified")
        else:
            result[name] = _load_named(name, rule, path, kind, models.parent, load_challenger, score_model)
    return result
