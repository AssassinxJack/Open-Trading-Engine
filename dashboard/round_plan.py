"""The steps of a Compass round and their parts, in ordinary round order.

Taken from engine/learning/auto_train.compass_job and compass_round.run with prepare_outcomes. Training does not read this
file and it is in no fingerprint: a running round never notices it. tests/engine/learning/test_round_plan.py fails when the code
has another order, another name or a new step.

Each step: its name as training writes it, when it runs at all (None: always), the receipt that proves it is done (None:
only this attempt's own times say so), its parts.
A part: its id, what it is, and "counted" when the round leaves something to count (dashboard/round_progress.py), or "long" when
nothing is counted while it can take most of the step: then the counted parts say nothing about the whole step.
"""
from engine.learning.compass_windows import UNSEEN_MONTHS

MONTH = "verify exit outcomes for "   # followed by the month: one step for every month of the round
TEACHING_STEPS = ("test whether the teaching works", "verify saved teaching evidence")

STEPS = (
    ("preparing Compass round", None, None, ()),
    ("verify paired preparation", "only for a round with strict paired evidence", None, ()),
    ("refresh complete monthly archives", "only if last month's files are not fixed for this round yet", None,
     (("files", "Check or download each file", "counted"),)),
    ("revalidate monthly archive intake", "only if the round goes on after a stop that came before its coins were fixed", None, ()),
    ("preflight complete Compass windows", "only if the coins and periods of this round are not fixed yet", None, ()),
    ("verify frozen monthly archives", None, "round.json", ()),
    ("verify paired scope and evidence", "when the paired exam requires it", None, ()),
    ("rank historical months", None, "outcome-plan.json", ()),
    ("replay the historical market union", "only if the replay of this round is not finished yet", "outcome-replay.json",
     (("coins", "Replay every coin over all its months", "counted"),
      ("join", "Join the coins into one trade table", None),
      ("parity", "Replay samples the old way and compare", "counted"),
      ("report", "Count how full the inputs are and write the report", None))),
    (MONTH, None, "outcome-{month}.json",
     (("coins", "Work out every exit rule for each coin", "counted"),
      ("publish", "Check the results and fix them for this round", None))),
    ("pin causal decision inputs", None, "inputs.json", ()),
    ("learn from the old years", None, "fit-history.json",
     (("old", "Work out the older years", "counted"),)),   # fit_history.prepare: once per coin and month, so by far the longest the first time
    (TEACHING_STEPS[0], "only if this round has not done it yet", "teaching.json", ()),
    (TEACHING_STEPS[1], "when reusing a passing teaching result", None, ()),
    ("fit one CPU LightGBM policy", "only if this round has no model yet", "policy.json", ()),
    ("score untouched evaluation", None, "heldout-decisions.jsonl.gz",
     (("decide", "Work out those months and let the models decide", "long"),)),
    ("compare frozen entry settings on untouched opportunities", "only if the round has no report yet", None, ()),
    ("replay paired offline accounts", "for the two exam accounts", None, ()),
    ("let a twin learn on, month by month", "when the separate post-exam comparison runs", None, ()),
    ("settle prior held-out outcomes", "only if the round has no report yet", None, ()),
    ("teach the winner everything up to today", "only after a passed exam", "refit.json", ()),
    ("publishing Compass paper account", "when a Demo handoff is allowed", "paper.json", ()),
)

# the steps of a One Engine round (engine/learning/engine_round.STAGES), between the first and the last one above.
ENGINE_STEPS = (
    ("read the feature table", None, "features.json", (("engine", "Work out the market numbers per coin", "counted"),)),
    ("let the scan look at every moment", None, "scan.json", (("engine", "Look for patterns before every half year", "counted"),)),
    ("test and qualify every strategy", None, "sweep/approved.json", (("engine", "Test every strategy with every setting", "counted"),)),
    ("teach the engine model", None, "policy.json", ()),
    ("lock the exam", None, "LOCK.json", ()),
    ("wait for the old champion's entries", "only while the best model is the desk's old champion", "closed-until-the-lock/entries.parquet",
     (("engine", "Forecasts it needs for its signals", "counted"),)),
    ("make the lists of every month", None, "months.json", (("engine", "Test every strategy once more, up to the end of the exam year", "counted"),)),
    ("sit the final exam", None, "exam.json", (("engine", "Judge every hour of every coin", "counted"),)),
    ("write the engine report", None, "report.json", ()),
)


def step_names(*, paired=False, engine=False):
    if engine:
        return [STEPS[0][0], *(name for name, *_ in ENGINE_STEPS), STEPS[-1][0]]
    names = [name for name, *_ in STEPS]
    if paired:  # Paired teaching uses the sealed history, before building this round's replay.
        names = [name for name in names if name not in TEACHING_STEPS]
        at = names.index("rank historical months")
        names[at:at] = TEACHING_STEPS
    return names


# The seven boxes of the Training page, and the box of Home's learning loop each belongs to: the only place that says so.
BOXES = (
    ("data", "Get the data ready", "inputs", ("preparing Compass round", "verify paired preparation", "refresh complete monthly archives", "revalidate monthly archive intake",
                                              "preflight complete Compass windows", "verify frozen monthly archives", "verify paired scope and evidence",
                                              "rank historical months", "read the feature table")),
    ("replay", "Replay all strategies", "test", ("replay the historical market union", "let the scan look at every moment", "test and qualify every strategy")),
    ("exits", "Work out the exits", "test", (MONTH,)),
    ("years", "Prepare and learn from the old years", "teach", ("pin causal decision inputs", "learn from the old years", *TEACHING_STEPS)),
    ("train", "Train the model", "teach", ("fit one CPU LightGBM policy", "teach the engine model")),
    ("exam", f"Exam on {UNSEEN_MONTHS} months", "exam", ("score untouched evaluation", "compare frozen entry settings on untouched opportunities",
                                                                "replay paired offline accounts", "let a twin learn on, month by month", "lock the exam", "wait for the old champion's entries", "make the lists of every month", "sit the final exam")),
    ("choose", "Record the verdict and any Demo handoff", "better", ("settle prior held-out outcomes",
                                                               "teach the winner everything up to today", "publishing Compass paper account",
                                                               "write the engine report")),
)
BOX_OF = {step: box for box, _name, _loop, steps in BOXES for step in steps}
LOOP_OF = {**{step: loop for _box, _name, loop, steps in BOXES for step in steps}, **dict.fromkeys(("teach the winner everything up to today",
           "write the engine report"), "refresh"), "let the scan look at every moment": "scan", "lock the exam": "lock"}


def step_groups(step, *, paired):
    if paired and step in TEACHING_STEPS:
        return "data", "inputs"
    return BOX_OF[step], LOOP_OF[step]
