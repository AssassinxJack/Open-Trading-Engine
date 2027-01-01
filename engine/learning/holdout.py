"""Months, days and the one rule about labels: nothing learns from a result that was not known yet.

The fixed legacy holdout was removed. Use the current round declared holdout instead.
"""
import calendar
import time

MARGIN = 14 * 86_400_000          # a replayed trade runs 14 days at most


def _index(month: str) -> int:
    y, m = map(int, month.split("-"))
    return y * 12 + m - 1


def _month(index: int) -> str:
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _ms(month: str) -> int:
    return calendar.timegm((*map(int, month.split("-")), 1, 0, 0, 0)) * 1000


_day = lambda ms: time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))  # noqa: E731


def label_before(decision_ms, label_end_ms, cutoff):
    """The last minute needed to price a label must be closed strictly before the cutoff."""
    return (label_end_ms > decision_ms) & (label_end_ms < cutoff)


def label_allowed(decision_ms, label_end_ms):
    """A label ends after its decision."""
    return label_end_ms > decision_ms
