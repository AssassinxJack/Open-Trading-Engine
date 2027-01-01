"""dashboard_data._tail_jsonl reads only the end of the log, with the same result as reading all of it."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dashboard_data import _tail_jsonl  # noqa: E402


def test_last_lines_of_a_log_larger_than_one_block(tmp_path):
    p = tmp_path / "decisions.jsonl"
    p.write_text("".join(json.dumps({"n": i, "pad": "x" * 200}) + "\n" for i in range(12000)) + '{"half":',
                 encoding="utf-8")   # about 2.6 MB; the bot is still writing the last line
    rows = _tail_jsonl(p, max_lines=5000)
    assert [rows[0]["n"], rows[-1]["n"], len(rows)] == [7001, 11999, 4999]


def test_small_and_missing_logs(tmp_path):
    p = tmp_path / "decisions.jsonl"
    assert _tail_jsonl(p) == []
    p.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert _tail_jsonl(p) == [{"a": 1}, {"a": 2}]


def test_an_unchanged_log_is_parsed_once(tmp_path):
    """/api/status reads Live's log in several places; while it does not change, the parsed list is kept."""
    p = tmp_path / "decisions.jsonl"
    p.write_text('{"a": 1}\n', encoding="utf-8")
    first = _tail_jsonl(p)
    assert _tail_jsonl(p) is first and _tail_jsonl(p, max_lines=1) is not first   # another length is its own
    with p.open("a", encoding="utf-8") as fh:
        fh.write('{"a": 2}\n')
    assert _tail_jsonl(p) == [{"a": 1}, {"a": 2}]                                 # it grew: read again
