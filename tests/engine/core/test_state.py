"""A state file a crash left unreadable must not keep a bot from starting."""
from state import DEFAULT_STATE, StateStore


def test_a_zero_filled_state_file_is_set_aside_and_the_market_starts_fresh(tmp_path, capsys):
    path = tmp_path / "BNB-USD_UM_XPERP-310523.json"
    path.write_bytes(b"\x00" * 1914)                      # Simulate an unreadable state file.
    st = StateStore(path)
    assert st.data == DEFAULT_STATE and "unreadable" in capsys.readouterr().out
    assert (tmp_path / "BNB-USD_UM_XPERP-310523.unreadable").read_bytes() == b"\x00" * 1914   # kept for a look
    st.set("last_exit_ms", 5)
    assert StateStore(path).get("last_exit_ms") == 5      # and it saves and loads again as usual
    for junk in ("", "[1, 2]", "{half"):                  # empty, not an object, cut off
        path.write_text(junk, encoding="utf-8")
        assert StateStore(path).data == DEFAULT_STATE


def test_b360_final_a_publish_asks_in_time_before_every_rename_try_and_is_never_late(tmp_path, monkeypatch):
    """durable_replace(in_time=...) asks after the flush and before each rename try (each Windows retry too): once it
    says no, the draft stays unpublished and the target untouched. Without in_time it publishes as before."""
    import ctypes
    import state

    draft, target = tmp_path / "a.zip.part", tmp_path / "a.zip"
    draft.write_bytes(b"new")
    asked, tries, real = [], [], state._replace

    def held(source, dest):   # Windows holds the file for every try
        tries.append(source)
        raise ctypes.WinError(32)
    monkeypatch.setattr(state, "_replace", held)
    monkeypatch.setattr(state.time, "sleep", lambda seconds: None)
    answers = iter([True, True, False])
    assert state.durable_replace(draft, target, in_time=lambda: asked.append(1) or next(answers)) is False
    assert (len(asked), len(tries)) == (3, 2) and draft.read_bytes() == b"new" and not target.exists()
    monkeypatch.setattr(state, "_replace", real)
    assert state.durable_replace(draft, target) is True and target.read_bytes() == b"new"
