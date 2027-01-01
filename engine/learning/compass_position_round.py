"""Freeze a position model and load it exclusively for Demo shadow observations."""

from engine.learning import manifest


def fit_shadow(folder, rows, pin, fit_cutoff, cutoff, protected):
    from engine.learning import compass_position

    def positions():
        for row in rows:
            path = row.get("position_path")
            if path and not any(path["opened_ms"] < stop and start <= path["label_end_ms"] for start, stop in protected):
                yield path

    history = compass_position.position_history(folder / "position-history", pin, positions)
    train, _ = compass_position.split(history, fit_cutoff, cutoff)
    fitted = compass_position.fit(train)
    body = {"schema": 1, "mode": "shadow", "input_pin": pin, "fit_cutoff_ms": fit_cutoff,
            "fit_rows": len(train), "label_basis": "hypothetical_quote", "status": "fitted" if fitted else "abstained"}
    if fitted:
        body.update(model_text=fitted["booster"].model_to_string(), features=fitted["features"], backend=fitted["backend"])
    else:
        body["reason"] = "insufficient settled hypothetical quote labels"
    return {**body, "version": manifest.digest(body)}


def load_shadow(snapshot):
    body = {key: value for key, value in snapshot.items() if key != "version"}
    if (snapshot.get("schema") != 1 or snapshot.get("mode") != "shadow"
            or snapshot.get("version") != manifest.digest(body)):
        raise ValueError("invalid frozen Compass position shadow")
    if snapshot.get("status") == "abstained" and "model_text" not in snapshot:
        return None
    if snapshot.get("status") != "fitted":
        raise ValueError("invalid Compass position shadow status")
    from lightgbm import Booster

    from engine.learning.compass_position import FEATURES

    booster = Booster(model_str=snapshot["model_text"])
    if tuple(snapshot["features"]) != FEATURES or tuple(booster.feature_name()) != FEATURES:
        raise ValueError("Compass position shadow features changed")
    return {"booster": booster, "features": snapshot["features"]}
