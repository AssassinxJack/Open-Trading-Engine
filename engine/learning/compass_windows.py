"""Which weeks a round learns from, stops on and is tested on."""

from engine.learning import holdout
from engine.learning.exam_window import WEEK_MS, monday_ms

FRAME_WEEKS = 1      # each of the two phases before the exam: as short as can be, nothing learns from them
UNSEEN_MONTHS = 12   # the newest whole months no part of the round learns, tunes, stops or chooses on
LEARN_ON_MONTHS = 6    # and behind them the months in which a twin learns on, month by month
# What an exam can say. Here because the page reads it too, and compass_report brings the trading code along.
NOT_PROVEN = "better, but not proven: these months were tested on before"
VERDICTS = ("improvement", "regression", "insufficient evidence", NOT_PROVEN)


class Deferred(ValueError):
    """The next complete, admissible Compass window is unavailable."""


def _windows(lo, hi, fit_weeks):
    stop = monday_ms(lo)
    middle = stop - fit_weeks * WEEK_MS
    start = middle - fit_weeks * WEEK_MS
    return {"train": [start, middle], "validation": [middle, stop], "evaluation": [lo, hi]}


def approved_paired():
    """The May 2025 exam and its six following learning months."""
    return _windows(holdout._ms("2025-05"), holdout._ms("2026-11"), FRAME_WEEKS)


def require_coverage(windows, months, archive_ms):
    """Apply the same complete-month and close-margin rules to the sealed calendar."""
    end = windows["evaluation"][1]
    if end + holdout.MARGIN > archive_ms:
        raise Deferred(f"the sealed calendar needs archive coverage through {holdout._day(end + holdout.MARGIN)} UTC "
                       "for the last trades to close")
    first = holdout._index(holdout._day(windows["train"][0])[:7])
    last = holdout._index(holdout._day(end - 1)[:7])
    missing = {holdout._month(i) for i in range(first, last + 1)} - set(months)
    if missing:
        raise Deferred("the sealed calendar lacks complete archive months: " + ", ".join(sorted(missing)))


def plan(months, archive_ms, *, fit_weeks):
    """The newest UNSEEN_MONTHS and LEARN_ON_MONTHS whole months whose last trades can have closed, and before them two phases of
    fit_weeks whole weeks. Those two only frame the source of the exam: learning takes the saved old years up to learning_end. No
    date of an earlier round moves it."""
    unseen = UNSEEN_MONTHS + LEARN_ON_MONTHS
    whole = {holdout._index(month) for month in months}
    for last in sorted(whole, reverse=True):
        lo, hi = holdout._ms(holdout._month(last - unseen + 1)), holdout._ms(holdout._month(last + 1))
        if hi + holdout.MARGIN > archive_ms:
            continue   # a trade decided on its last day can still be open
        windows = _windows(lo, hi, fit_weeks)
        start = windows["train"][0]
        if whole.issuperset(range(holdout._index(holdout._day(start)[:7]), last + 1)):
            return windows
    raise Deferred(f"fewer than {unseen} unseen months with closed trades and {2 * fit_weeks} weeks before them")


def fixed(window):
    """The first UNSEEN_MONTHS of the exam: there the model never changes, and only they decide which model is better."""
    first = holdout._index(holdout._day(window[0])[:7])
    return [window[0], min(window[1], holdout._ms(holdout._month(first + UNSEEN_MONTHS)))]


def half(window):
    """The first moment of the second half of the unseen months; None for a window inside one month."""
    first, last = (holdout._index(holdout._day(ms)[:7]) for ms in (window[0], window[1] - 1))
    return holdout._ms(holdout._month(first + (last - first + 1) // 2)) if last > first else None


def learning_end(windows):
    """The one border of learning: nothing a model learns from may be known at or after this moment."""
    return windows["validation"][1]
