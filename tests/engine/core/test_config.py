"""Exit rule per environment: apply_env lays config.EXIT_RULES over "risk"; Configure OKX Keys option 5 sets it."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEFAULTS, EXIT_RULES, ConfigError, _merge, apply_env  # noqa: E402


def test_each_environment_gets_its_own_exit_rule():
    s = _merge(DEFAULTS, {"exit_rule": {"demo": "atr_1u", "live": "vast"}})
    demo, live = apply_env(s, "demo")["risk"], apply_env(s, "live")["risk"]
    assert (demo["exit_rule"], demo["stop_mode"], demo["atr_bar"]) == ("atr_1u", "atr", "1H")
    assert (live["exit_rule"], live["stop_mode"], live["breakeven_trigger_pct"]) == ("vast", "pct", 0.005)
    assert apply_env(DEFAULTS, "live")["risk"]["exit_rule"] == "vast"
    assert all(apply_env(_merge(DEFAULTS, {"exit_rule": {"demo": r}}), "demo")["risk"]["exit_rule"] == r for r in EXIT_RULES)
    with pytest.raises(ConfigError):
        apply_env(_merge(DEFAULTS, {"exit_rule": {"live": "atr_4u"}}), "live")


@pytest.mark.skip(reason="Owner-only configuration CLI module is protected and unavailable in the guarded checkout")
def test_configure_menu_sets_the_rule_and_keeps_the_rest(tmp_path, monkeypatch):
    import configure_keys

    f = tmp_path / "desk-config.json"
    f.write_text(json.dumps({"okx": {"api_key": "k"}, "exit_rule": {"demo": "vast"}}), encoding="utf-8")
    monkeypatch.setattr(configure_keys, "SETTINGS", f)
    answers = iter(["live", "atr_5m"])
    monkeypatch.setattr(configure_keys, "ask", lambda prompt, hidden=False: next(answers))
    data = configure_keys.load()
    configure_keys.edit_rule(data)
    saved = json.loads(f.read_text(encoding="utf-8"))
    assert saved == {"okx": {"api_key": "k"}, "exit_rule": {"demo": "vast", "live": "atr_5m"}}
    answers = iter(["demo", "atr_4u"])                       # not a choice: nothing saved
    configure_keys.edit_rule(saved)
    assert json.loads(f.read_text(encoding="utf-8"))["exit_rule"]["demo"] == "vast"
    # Cow Milker is picked at Live's Start, not in this menu (configure_keys.py is not opened by sessions)
    assert set(configure_keys.RULES) == set(EXIT_RULES) - {"cow_milker", "cow_milker_tight"}
