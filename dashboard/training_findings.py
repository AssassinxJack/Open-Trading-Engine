"""Bounded, typed tables from the reports attached to a Training step."""

from collections import Counter
import math
import re

from dashboard.training_replay_findings import replay_findings


def obj(value):
    return value if isinstance(value, dict) else {}


def rows(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def number(value):
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


def text(value):
    if isinstance(value, str):
        return re.sub(r"(?:[A-Za-z]:|\\\\)[^\s]*[\\/]", "", " ".join(value.split()))[:420] or None
    return None


def names(value):
    return ", ".join(value for item in (value[:50] if isinstance(value, (list, tuple)) else [])
                     if (value := text(item))) or None


def fields(record, *keys):
    return tuple(record.get(key) for key in keys)


def match_count(values, label):
    return f"{len(values):,} {label}" if isinstance(values, (dict, list)) else None


def bps(value):
    return f"{value:+,.2f}" if (value := number(value)) is not None else None


def share(value):
    return f"{value:.1%}" if (value := number(value)) is not None else None


def note(*parts):
    return " · ".join(cleaned for part in parts if (cleaned := text(part)))


class Findings:
    def __init__(self):
        self.facts = []
        self.tables = []
        self.notes = []

    def fact(self, label, value, *, lead=False):
        value = text(value) or number(value)
        if value is not None:
            self.facts.append({"label": label, "value": value, "lead": lead})

    def table(self, title, columns, entries, *, maximum=40):
        clean = [[text(cell) or number(cell) for cell in row] for row in entries]
        clean = [row for row in clean if len(row) == len(columns) and any(cell is not None for cell in row[1:])]
        if clean:
            self.tables.append({"title": title, "columns": columns, "rows": clean[:maximum], "total": len(clean)})

    def note(self, message):
        if message := text(message):
            self.notes.append(message)

    def report(self, receipt):
        if self.facts or self.tables or self.notes:
            return {"source": receipt, "facts": self.facts, "tables": self.tables, "notes": self.notes}
        return None


def loss_review(out, report, controls):
    out.fact("Losing trades", report.get("losers"), lead=True)
    out.fact("Trades reviewed", report.get("trades"), lead=True)
    out.fact("Total loss magnitude (bps summed)", report.get("loss_bps"))
    out.fact("Round-trip cost (bps)", report.get("cost_bps"))
    out.table("Share of loss by tag", ("Tag", "Share of loss magnitude", "Losing trades", "Share of losing trades"), (
        (row.get("cause"), share(row.get("loss_share")), row.get("n"), share(row.get("share")))
        for row in rows(report.get("causes")) if row.get("measurable") is not False))
    for row in rows(report.get("causes")):
        if row.get("measurable") is False:
            out.note(note(row.get("cause"), "not measurable with this report's columns"))
    by_strategy = obj(report.get("by_strategy"))
    counts = [(strategy, sum(number(row.get("n")) or 0 for row in rows(tags))) for strategy, tags in by_strategy.items() if isinstance(tags, list)]
    out.table("Strategies by losing-trade count", ("Strategy", "Losing trades"), sorted(counts, key=lambda row: -row[1]))
    if fix := obj(report.get("fix")):
        out.fact("Filter tested on the same trades", fix.get("filter"))
        out.table("Attainable effect in the historical filter test", ("Sample", "Trades", "Mean after costs (bps/trade)", "Total (bps summed)"), (
            ("All trades", fix.get("trades_all"), bps(fix.get("per_trade_all_bps")), fix.get("total_all_bps")),
            ("With filter", fix.get("trades_kept"), bps(fix.get("per_trade_kept_bps")), fix.get("total_kept_bps"))))
        out.fact("Filter verdict", fix.get("said"))
    if controls:
        out.fact("Tests on separate trades", controls.get("said"))
        attempts = [(cohort, trial) for cohort in rows(controls.get("cohorts")) for trial in rows(cohort.get("tests"))]
        out.table("One-change controls on unseen trades", ("Strategy / situation", "Change", "Trades", "Gain vs control (bps)", "Verdict"), (
            (note(cohort.get("strategy"), cohort.get("situation")), trial.get("change"), trial.get("n"),
             bps(trial.get("mean_bps")), note(trial.get("verdict"), trial.get("why"))) for cohort, trial in attempts))
    out.table("Controls proposed for replay", ("Loss tag", "Share of loss", "Proposed change"), (
        (row.get("name"), share(row.get("share")), row.get("idea")) for row in rows(report.get("proposals"))))


def situation_map(out, report):
    for label, key in (("Trades mapped", "trades"), ("Input tests", "tests"), ("Passed multiple-test guard", "holds"),
                       ("Paired input tests", "pair_tests"), ("Pairs held", "pairs_hold")):
        out.fact(label, report.get(key), lead=key in {"tests", "holds"})
    surviving = rows(report.get("survivors"))
    out.table("Strongest saved input tests", ("Strategy", "Situation", "Input", "Measured result", "High minus low (bps)", "Chance p"), (
        (r.get("strategy"), r.get("situation"), r.get("column"), r.get("result"), bps(r.get("diff_bps")), r.get("p_chance"))
        for r in surviving[:10]))
    if report.get("holds") == 0:
        out.note("No input test passed the multiple-test guard.")
    out.table("Saved pairs of inputs", ("Strategy", "Inputs", "Better third (bps)", "Worse third (bps)"), (
        (r.get("strategy"), names(r.get("columns")), bps(r.get("high_bps")), bps(r.get("low_bps")))
        for r in rows(report.get("pairs"))[:5] if r.get("holds") is True))


def replay_tables(stage, report, receipt, train):
    replay = replay_findings(train, report, receipt["recorded_s"])
    if not replay:
        return {"recorded_s": receipt["recorded_s"], "tables": []}
    out = Findings()
    if stage == "loss review":
        for key, title in (("loss_by_coin", "Coins with the largest losses"), ("loss_by_strategy", "Strategies with the largest losses")):
            ranked = sorted(replay[key], key=lambda row: -row[2])
            out.table(title, ("Name", "Share of loss", "Loss magnitude (bps summed)", "Losing trades"), (
                (name, share(loss / replay["loss_bps"]) if replay["loss_bps"] else None, round(loss, 1), n)
                for name, n, loss in ranked[:8]))
    else:
        cells = []
        for label, strategies in replay["situations"].items():
            n = sum(row[1] for row in strategies)
            ranked = sorted((net / count, name) for name, count, net in strategies)
            worst, best = ranked[0], ranked[-1]
            cells.append((label, n, bps(sum(row[2] for row in strategies) / n),
                          f"{best[1]} ({bps(best[0])})", f"{worst[1]} ({bps(worst[0])})"))
        out.table("Market cells from the report's replay table", ("BTC trend / volatility", "Trades", "Mean after costs (bps/trade)",
                  "Best strategy (bps)", "Worst strategy (bps)"), cells)
    return {"recorded_s": receipt["recorded_s"], "tables": out.tables}


def comparison_table(out, title, results, *, maximum=40):
    out.table(title, ("Comparison", "Trades", "Mean (bps)", "Low (bps)", "High (bps)", "Verdict / reason"), (
        (label, row.get("n") if row.get("n") is not None else row.get("trades"),
         bps(next((row[key] for key in ("mean", "mean_bps", "net_bps", "per_trade_bps") if number(row.get(key)) is not None), None)),
         bps(row.get("low")), bps(row.get("high")), note(row.get("label") or row.get("verdict"), row.get("why")))
        for label, row in results if isinstance(row, dict)), maximum=maximum)


def selector(out, report):
    out.fact("Complete signals", report.get("complete_signals"), lead=True)
    out.fact("Policy", report.get("policy_source"))
    out.fact("Position cap in this test", report.get("position_limit"))
    context = obj(report.get("by_strategy_context"))
    selections = []
    for strategy, situations in context.items():
        for situation, found in obj(situations).items():
            found = obj(found)
            selections.append((situation, strategy, names(list(obj(found.get("exits")))) or found.get("exit"),
                               found.get("n"), bps(found.get("mean"))))
    policy = obj(report.get("policy"))
    for situation, cell in obj(policy.get("cells") or report.get("cells")).items():
        if cell is None or cell is False:
            selections.append((situation, "No trade", None, None, None))
        elif isinstance(cell, dict):
            selections.append((situation, cell.get("strategy"), cell.get("exit"), cell.get("n"), bps(cell.get("mean_bps"))))
    reports = obj(report.get("reports"))
    selected = obj(reports.get("selector"))
    if selected.get("n") == 0 and not selections:
        selections = [(f"{trend}, {mood}", "No trade", None, 0, None) for trend in ("rising", "falling", "sideways")
                      for mood in ("calm", "wild")]
        out.note("In the recorded test the selector picked zero trades across all situations.")
    out.table("Choices by market situation", ("Situation", "Strategy", "Exit", "Trades", "Mean (bps)"), selections)
    out.fact("Historical forward selector verdict", note(selected.get("label"), selected.get("why")), lead=True)
    comparison_table(out, "Historical forward results and controls", reports.items())
    paired = obj(reports.get("selector minus champion"))
    out.fact("Paired comparison with champion", note(paired.get("verdict"), paired.get("why")))
    out.fact("Mean paired difference (bps per opportunity)", bps(paired.get("mean_delta_bps")))
    out.table("Matched opportunities by market situation", ("Situation", "Both", "Selector only", "Champion only", "Neither"), (
        (name, *fields(row, "both", "only selector", "only champion", "neither"))
        for name, row in obj(obj(paired.get("choices")).get("by_regime")).items() if isinstance(row, dict)))
    prospective = [row for row in obj(report.get("research_results")).values() if isinstance(row, dict)
                   and text(row.get("kind")) in {"selector", "selector_b128", "selector_b166"}]
    totals = Counter((row.get("kind"), text(row.get("post_freeze")) or ("After freeze" if row.get("post_freeze") is True else None),
                      text(row.get("state")), text(row.get("label"))) for row in prospective)
    out.table("Prospective tests of frozen selector policies", ("Policy", "After-freeze evidence", "Run status", "Verdict", "Candidates"), (
        (*key, count) for key, count in totals.items()))
    for kind, title in (("unified_selector", "Unified-selector challenger"), ("loss_fix_challenger", "Loss-fix challenger")):
        result = obj(report.get(kind))
        out.fact(title, note(result.get("state"), result.get("reason")))
    out.note(obj(report.get("opportunity_accounting")).get("said"))


def attribution(out, report):
    out.fact("Trades attributed", report.get("trades"), lead=True)
    out.fact("Test window", report.get("window"))
    out.fact("Comparison view", report.get("view"))
    comparison_table(out, "Entry and cost attribution", ((r.get("said") or r.get("key"), r) for r in rows(report.get("stages"))))
    out.table("Gates and their measured contribution", ("Gate", "Difference (bps)", "Fixed-cost difference (bps)", "Verdict"), (
        (r.get("said") or r.get("key"), bps(r.get("diff")), bps(r.get("fixed_diff")), r.get("label"))
        for r in rows(report.get("gates"))))
    paired_exits(out, report)


def random_entries(out, report):
    random = [n for n in (report.get("random_bps") or []) if number(n) is not None] if isinstance(report.get("random_bps"), list) else []
    out.fact("Trades compared", report.get("trades"), lead=True)
    out.fact("Momentum entry mean (bps/trade)", bps(report.get("accel_bps")))
    out.note(report.get("said"))
    if random and (mean := number(report.get("accel_bps"))) is not None:
        ahead, tied = sum(value > mean for value in random), sum(value == mean for value in random)
        out.fact("Rank among momentum and the random sets", f"{ahead + 1} of {len(random) + 1}" + (f" ({tied} tied)" if tied else ""), lead=True)
        out.table("Random entry means ranked from best to worst", ("Set", "Mean after costs (bps/trade)"), (
            (f"Random set {index}", bps(value)) for index, value in sorted(enumerate(random, 1), key=lambda row: -row[1])))


def fragility(out, report):
    score, champion = (obj(report.get(name)) for name in ("score", "champion"))
    out.fact("Champion threshold verdict", champion.get("verdict"), lead=True)
    out.fact("Entry score cutoff", score.get("min_score"))
    out.note(report.get("rule"))
    for label, tested in (("Strategy score sensitivity", rows(score.get("strategies"))), ("Champion threshold sensitivity", [champion])):
        out.table(label, ("Strategy / model", "Threshold", "Trades", "Mean after costs (bps)", "Verdict"), (
            (r.get("strategy") or r.get("model"), point.get("at"), point.get("n"), bps(point.get("mean")), point.get("said") or r.get("verdict"))
            for r in tested for point in rows(r.get("rows"))))


def executable(out, report):
    for label, key in (("Trades compared", "trades"), ("Coins", "coins"), ("Position cap", "max_positions")):
        out.fact(label, report.get(key), lead=key == "trades")
    out.table("Raw, overlap-adjusted and executable views", ("Strategy", "View", "Trades / effective trades", "Fixed costs (bps)",
              "Simulated costs (bps)", "Simulated-cost verdict"), (
        (row.get("strategy"), view, stats.get("n"), bps(stats.get("mean")), bps(obj(stats.get("sim")).get("mean")),
         obj(stats.get("sim")).get("label")) for row in rows(report.get("strategies"))
        for view in ("raw", "weighted", "executable") if (stats := obj(row.get(view)))))


def search(out, report):
    population, tested = (rows(report.get(name)) for name in ("population", "tested"))
    held = sum(obj(row.get("unseen")).get("passed") is True for row in tested)
    out.fact("Candidates searched", match_count(report.get("population"), "candidates"), lead=True)
    out.fact("Tested on unseen trades", match_count(report.get("tested"), "candidates"))
    if isinstance(report.get("tested"), list):
        out.fact("Held on unseen trades", held, lead=True)
    out.table("Highest ranked candidates on the search sample", ("Candidate", "Trades", "Mean (bps)", "Worse-half mean (bps)"), (
        (row.get("words") or row.get("id"), score.get("n"), bps(score.get("per_trade_bps")), bps(score.get("fitness")))
        for row in population if number((score := obj(row.get("score"))).get("fitness")) is not None), maximum=8)
    out.table("Unseen-trade results", ("Candidate", "Trades", "Mean (bps)", "Verdict"), (
        (row.get("words") or row.get("id"), unseen.get("n"), bps(unseen.get("per_trade_bps")) if unseen.get("n") else None,
         unseen.get("answer") or ("Held" if unseen.get("passed") is True else None))
        for row in sorted(tested, key=lambda item: not (obj(item.get("unseen")).get("passed") is True))
        if (unseen := obj(row.get("unseen")))), maximum=12)


def situation_switch(out, report):
    cells = rows(report.get("cells"))
    if isinstance(report.get("cells"), list):
        out.fact("Cells selected", f"{sum(isinstance(row.get('trade'), dict) and bool(row['trade']) for row in cells)} of {len(cells)}", lead=True)
    out.fact("Newest month checked", report.get("check_month"))
    out.table("Selected strategies and exits", ("Situation", "Coins", "Strategy", "Exit", "Check trades", "Check mean (bps)", "Reason"), (
        (row.get("situation"), row.get("coins"), trade.get("strategy") or ("No trade" if "trade" in row else None),
         trade.get("exit"), obj(row.get("pick")).get("check_n"), bps(obj(row.get("pick")).get("check_bps")), row.get("said"))
        for row in cells for trade in (obj(row.get("trade")),)))


def count_verdicts(out, verdicts):
    counts = Counter(text(v) for v in verdicts)
    counts.pop(None, None)
    if counts:
        for label in ("PROVEN", "REJECTED", "NOT ENOUGH EVIDENCE"):
            out.fact(label, sum(n for verdict, n in counts.items() if verdict.upper() == label or
                     (label == "NOT ENOUGH EVIDENCE" and verdict.lower() in {"insufficient", "not enough evidence yet", "inconclusive"})), lead=True)
        for verdict, n in counts.items():
            if verdict.lower() not in {"proven", "rejected", "insufficient", "not enough evidence", "not enough evidence yet", "inconclusive"}:
                out.fact(verdict.capitalize(), n)


def adaptive_exit(out, report):
    out.fact("Decisions", report.get("decisions"), lead=True)
    out.fact("Candidates", match_count(report.get("candidates"), "exits"))
    out.fact("Decisions left out", report.get("left_out"))
    window, frozen = (obj(report.get(name)) for name in ("window_test", "frozen"))
    out.fact("Historical holdout months", names(window.get("tested_on")))
    out.fact("After-freeze trades", frozen.get("trades_after"))
    out.note(frozen.get("why_none"))
    answers = [(label, obj(report.get(key))) for label, key in (("Exit chosen at entry", "exit_at_entry"), ("In-trade control", "in_trade"))]
    count_verdicts(out, (answer.get("answer") for _, answer in answers))
    out.table("Prospective decision", ("Test", "Trades", "Verdict", "Reason"), (
        (label, *fields(answer, "n", "answer", "why")) for label, answer in answers))
    hist = obj(window.get("net_bps"))
    out.table("Historical window tests after costs", ("Exit", "Net (bps/trade)"), ((label, bps(v)) for label, v in hist.items()), maximum=48)
    out.table("Frozen exit choices", ("Strategy / situation / coin group", "Exit"), obj(frozen.get("cells")).items(), maximum=48)


def in_position(out, report):
    trial = obj(report.get("test"))
    out.fact("Test trades", trial.get("trades"), lead=True)
    out.fact("Earlier exits", trial.get("exits"), lead=True)
    out.fact("Base exit", report.get("base"))
    out.fact("Mean earlier by (minutes)", trial.get("earlier_by_min_mean"))
    out.table("Fixed-cost comparison", ("Exit", "Mean after costs (bps/trade)"), (
        ("Base", bps(trial.get("base_mean_bps"))), ("In-position challenger", bps(trial.get("challenger_mean_bps"))),
        ("Gain versus base", bps(trial.get("mean_gain_bps")))))
    ledger = rows(report.get("ledger"))
    count_verdicts(out, (row.get("label") for row in ledger))
    out.table("Evidence verdict", ("Test", "Verdict", "Reason"), (fields(row, "what", "label", "why") for row in ledger))


def opposite_exit(out, report):
    variants = [(name, row) for name, row in obj(report.get("variants")).items() if isinstance(row, dict)]
    count_verdicts(out, (row.get("verdict") for _, row in variants))
    out.table("Close at opposite signal versus hold", ("Variant", "Historical exits affected", "Gain (bps)", "Post-freeze exits", "Verdict / reason"), (
        (name, hist.get("affected"), bps(obj(hist.get("gain_sim")).get("mean_bps")),
         obj(row.get("after_freeze")).get("affected"), note(row.get("verdict"), row.get("why")))
        for name, row in variants for hist in (obj(row.get("history")),)))


def demo_exits(out, report):
    tests = rows(report.get("tests"))
    by_account = {name: row.get("answer") for row in tests if isinstance(row.get("accounts"), list)
                  for name in row["accounts"] if isinstance(name, str)}
    count_verdicts(out, by_account.values() if by_account else (row.get("answer") for row in tests))
    out.table("Demo accounts and their exit verdicts", ("Accounts", "Variant", "Control", "Verdict", "Reason"), (
        (names(row.get("accounts")) or row.get("strategy"), *fields(row, "variant", "control", "answer", "why")) for row in tests))


def paired_exits(out, report):
    exits = rows(report.get("exits"))
    out.fact("Paired variants", match_count(report.get("exits"), "variants"), lead=True)
    if exits:
        for label, count in Counter(text(row.get("label")) for row in exits).items():
            if label:
                out.fact(label.capitalize(), count)
    out.table("Exit variants against their bases", ("Variant", "Base", "Paired trades", "Base (bps)", "Variant (bps)", "Difference (bps)", "Verdict"), (
        (row.get("variant"), row.get("base"), row.get("n"), bps(obj(row.get("base_net")).get("mean")),
         bps(obj(row.get("variant_net")).get("mean")), bps(row.get("diff")), row.get("label")) for row in exits))


def cow_milker(out, report):
    estimate, replay = (obj(report.get(key)) for key in ("estimate", "replay"))
    out.fact("Trades in estimate", estimate.get("trades"), lead=True)
    for key, label in (("milk_trigger_bps", "Lock trigger (bps)"), ("milk_lock_bps", "Locked gain (bps)"),
                       ("milk_giveback", "Giveback fraction"), ("milk_cost_bps", "Round-trip cost (bps)")):
        out.fact(label, obj(report.get("settings")).get(key))
    out.note(estimate.get("label"))
    out.fact("Full replay date", replay.get("date"))
    for title, by_strategy in (("Historical estimate", {"All trades": estimate.get("all"), **obj(estimate.get("by_strategy"))}),
                               ("Saved full replay", obj(replay.get("by_strategy")))):
        out.table(title, ("Strategy", "Trades", "Base (bps/trade)", "Cow Milker (bps/trade)"), (
            (name, row.get("n"), bps(row.get("now_per_trade_bps")), bps(row.get("cow_per_trade_bps")))
            for name, row in by_strategy.items() if isinstance(row, dict)))


def cow_variants(out, report, summary):
    candidates = [row for row in rows(report.get("tested")) if row.get("what") == "cow settings test"]
    if not candidates:
        return
    out.fact("Variants with a saved result", len(candidates), lead=True)
    shortlist = re.search(r"\bshortlist (\d+)\b", summary or "")
    if shortlist:
        out.fact("Shortlist size recorded in the round log", int(shortlist[1]))
    ranked = sorted(candidates, key=lambda row: number(row.get("mean_bps")) if number(row.get("mean_bps")) is not None else -math.inf,
                    reverse=True)
    out.table("Recorded variants ordered by mean", ("Variant", "Trades", "Mean after costs (bps)", "Verdict / reason"), (
        (row.get("candidate"), row.get("n"), bps(row.get("mean_bps")), note(row.get("verdict"), row.get("why"))) for row in ranked))


def final_exam(out, report):
    window = report.get("window") if isinstance(report.get("window"), dict) else {}
    out.fact("Exam window", window.get("text"))
    for label, key in (("Verdict", "verdict"), ("Reason", "why"), ("Candidate waiting for evidence", "waiting"),
                       ("Candidates queued", "queued"), ("Overlap warning", "overlap_warning")):
        out.fact(label, report.get(key), lead=key == "verdict")
    out.table("Verdict by challenger", ("Model", "Verdict", "Reason"), (fields(row, "model", "verdict", "why")
              for row in rows(report.get("challengers"))))


def model_folds(out, models, title="Held-out folds by model"):
    out.table(title, ("Model", "Trades", "Mean after costs (bps/trade)", "Months tested", "Months above zero"), (
        (name, row.get("n"), bps(row.get("net_bps")), row.get("months_tested"), row.get("months_above"))
        for name, row in obj(models).items() if isinstance(row, dict)))


def walk_forward(out, report):
    out.fact("Held-out folds", match_count(report.get("months"), "months"), lead=True)
    model_folds(out, report.get("models"))


def adaptation(out, report):
    frozen, situations, paper = (obj(report.get(name)) for name in ("frozen", "situations", "paper"))
    for label, result in (("Frozen versus refit", frozen), ("Performance by situation", situations), ("Paper comparison", paper)):
        out.fact(label, result.get("said"))
    model_folds(out, frozen.get("total"), "Learning versus frozen controls")
    out.table("Model versus best strategy by situation", ("Situation", "Model trades", "Model mean (bps)", "Best strategy", "Strategy mean (bps)", "Verdict"), (
        (r.get("situation"), model.get("n"), bps(model.get("net_bps")), best.get("strategy"), bps(best.get("net_bps")), r.get("said"))
        for r in rows(situations.get("rows")) for model, best in ((obj(r.get("model")), obj(r.get("best"))),)))


def input_months(out, report):
    out.fact("Inputs scored", match_count(report.get("inputs"), "inputs"), lead=True)
    out.fact("Months covered", match_count(report.get("months"), "months"))
    inputs = sorted(rows(report.get("inputs")), key=lambda row: -abs(number(row.get("mean")) or 0))
    out.table("Strongest average input scores", ("Input", "Mean score", "Months", "Months in same direction"), (
        fields(r, "input", "mean", "months", "same_sign") for r in inputs), maximum=12)


def outcome_table(out, report):
    for label, key in (("Coin-months replayed", "replayed"), ("Coin-months reused", "reused"), ("Variants", "variants")):
        value = report.get(key)
        out.fact(label, len(value) if isinstance(value, list) else value, lead=key != "variants")
    out.fact("Coins left out", names(report.get("left_out")))
    out.fact("Comparison months", names(report.get("window")))
    cow = obj(report.get("cow_table"))
    out.fact("Cow table", cow.get("said"))


def bootstrap(out, report):
    tests = rows(report.get("rows"))
    out.fact("Chance-test results", match_count(report.get("rows"), "results"), lead=True)
    out.fact("Resamples", report.get("draws"))
    out.table("Chance tests with the largest recorded samples", ("Result", "Unit", "Trades", "Mean", "Low", "High", "Chance p", "Worst drawdown (95%)"), (
        fields(row, "name", "unit", "n", "mean", "low", "high", "p", "drawdown95")
        for row in sorted(tests, key=lambda row: -(number(row.get("n")) or 0))), maximum=12)


def demo_feedback(out, report):
    out.fact("Accounts compared", match_count(report.get("accounts"), "accounts"), lead=True)
    out.fact("Flagged accounts", names(report.get("flagged")))
    accounts = sorted(rows(report.get("accounts")), key=lambda row: (not bool(row.get("flag")), -abs(number(row.get("gap_bps")) or 0)))
    out.table("Demo and matched Training exits", ("Account", "Demo trades", "Demo mean (bps)", "Training trades", "Training mean (bps)", "Gap (bps)", "Flag"), (
        (row.get("account"), row.get("demo_trades"), bps(row.get("demo_mean_bps")), row.get("train_trades"),
         bps(row.get("train_mean_bps")), bps(row.get("gap_bps")), row.get("flag")) for row in accounts), maximum=15)


def evidence(out, report):
    out.fact("All-time evidence looks", report.get("looks_total"))
    out.fact("Results in this report", match_count(report.get("this_round"), "results"), lead=True)
    for label, n in obj(report.get("labels")).items():
        out.fact(label.capitalize(), n)
    tests = sorted(rows(report.get("this_round")), key=lambda row: (row.get("label") == "inconclusive", -(number(row.get("n_trades")) or 0)))
    out.table("Evidence and its verdict", ("Comparison", "Trades", "Mean", "Unit", "Verdict / reason"), (
        (row.get("what"), row.get("n_trades"), bps(row.get("mean_bps")), row.get("unit"), note(row.get("label"), row.get("why")))
        for row in tests), maximum=15)


def experience(out, report):
    for kind in ("live", "paper"):
        out.fact(f"{kind.capitalize()} trades", obj(report.get("trades")).get(kind), lead=True)
        out.fact(f"{kind.capitalize()} with matched inputs", obj(report.get("joined")).get(kind))
    out.fact("Situations covered", report.get("situations"))
    out.table("Live versus paper matches", ("Strategy", "Paper account", "Trades", "Live (bps)", "Paper (bps)", "Gap (bps)"), (
        fields(row, "strategy", "paper_account", "n", "live_bps", "paper_bps", "gap_bps") for row in rows(report.get("reality_gap"))))


def cycle(out, report):
    out.fact("Tests recorded", match_count(report.get("tested"), "tests"), lead=True)
    out.note(report.get("said"))
    out.table("Verdict counts", ("Verdict", "Tests"), Counter(text(row.get("verdict")) or "Not recorded"
              for row in rows(report.get("tested"))).most_common())
    out.table("Experiments offered to Demo", ("Test", "Reason"), (
        fields(row, "test", "why") for row in rows(report.get("offered")) + rows(report.get("research_offered"))))


def ledger(out, report):
    out.fact("Ledger entries", match_count(report.get("rows"), "entries"), lead=True)
    out.table("Ledger decisions", ("State", "Entries"), obj(report.get("states")).items())


def blend(out, report):
    out.fact("Blend disposition", "Promoted" if report.get("promoted") is True else "Report only" if report.get("promoted") is False else None, lead=True)
    out.fact("Selection overlap (%)", obj(report.get("overlap")).get("percent"))
    exams = obj(report.get("exam"))
    out.table("Blend arms", ("Arm", "Verdict", "Final exam"), ((arm, verdict, exams.get(arm)) for arm, verdict in obj(report.get("answers")).items()))


def drift(out, report):
    for key, label in (("inputs", "Input series"), ("errors", "Strategy / exit series")):
        data = obj(report.get(key))
        out.fact(label, len(data) if isinstance(report.get(key), dict) else None)
        out.table(label, ("Series", "Recorded observations"), ((name, len(series)) for name, series in data.items()
                  if isinstance(series, list)), maximum=12)


def factorial(out, report):
    out.fact("Verdict", report.get("verdict"), lead=True)
    out.fact("Reason", report.get("why"))
    out.fact("Shared opportunities", report.get("opportunities"))
    out.table("Entry and exit combinations", ("Arm", "Trades", "Mean (bps)", "Verdict vs zero"), (
        (row.get("name"), row.get("trades"), bps(row.get("net_per_trade_bps")), row.get("versus_zero")) for row in rows(report.get("arms"))))


def tuning(out, report):
    out.fact("Trials", report.get("trials"), lead=True)
    out.fact("Verdict", report.get("said") or report.get("verdict"))
    out.table("Saved trial results", ("Trial", "Trades", "Mean (bps)", "Verdict"), (
        fields(row, "trial", "n", "mean_bps", "verdict") for row in rows(report.get("tries"))), maximum=12)


def replay_store(out, report):
    for label, key in (("Coin-months replayed", "replayed"), ("Coin-months reused", "reused"), ("Coins resumed", "coins_resumed")):
        out.fact(label, report.get(key), lead=key != "coins_resumed")
    out.note(report.get("said"))
    out.table("Matched parity samples", ("Coin", "Comparison from", "Rows", "Result"), (
        (r.get("coin"), r.get("from"), r.get("rows"), "Matched" if r.get("same") is True else "Different" if r.get("same") is False else None)
        for r in rows(report.get("parity"))))


def prune(out, report):
    for key in ("kept", "removed", "eligible", "saved"):
        value = report.get(key)
        out.fact(key.capitalize(), len(value) if isinstance(value, list) else value)
    out.note(report.get("said"))


PROJECTORS = {
    "walk-forward": walk_forward, "adaptation": adaptation, "input months": input_months, "attribution": attribution,
    "random entries": random_entries, "strategy search": search, "situation switch": situation_switch, "fragility": fragility,
    "executable view": executable, "cow replay": outcome_table, "cow milker": cow_milker, "adaptive exit": adaptive_exit,
    "in-position": in_position, "opposite exit": opposite_exit, "demo exits": demo_exits, "b241 exits": paired_exits,
    "strategy selector": selector, "selector drift": drift, "factorial": factorial, "tune": tuning, "bootstrap": bootstrap,
    "final exam": final_exam, "demo feedback": demo_feedback, "evidence": evidence, "experience": experience,
    "cycle": cycle, "ledger": ledger, "blend": blend, "replay": replay_store, "prune": prune,
}


def project(stage, data, receipt, *, controls=None, summary=None):
    out = Findings()
    if stage == "loss review":
        loss_review(out, data, controls)
    elif stage == "situation map":
        situation_map(out, data)
    elif stage == "cow settings":
        cow_variants(out, data, summary)
    elif stage in PROJECTORS:
        PROJECTORS[stage](out, data)
    return out.report(receipt)


def champion_tests(tests, source):
    out = Findings()
    entries = []
    names = {"challenger": "Challenger", "breakout": "Breakout", "massa": "Crowd rule"}
    for test in tests:
        model = test.get("challenger")
        verdicts = obj(test.get("won"))
        compared = [won for won in verdicts.values() if type(won) is bool]
        for key, player in obj(test.get("players")).items():
            if not isinstance(player, dict):
                continue
            verdict = (f"Won {sum(compared)} of {len(compared)} comparisons" if compared else None) if key == "challenger" else (
                "Challenger won" if verdicts.get(key) is True else "Challenger lost" if verdicts.get(key) is False else None)
            entries.append((model, names.get(key, key), player.get("n"), bps(player.get("per_trade_bps")), verdict))
    if entries:
        out.fact("Model tests", len(tests), lead=True)
        out.note("Each model and its controls use that test's own held-out window.")
        out.table("Champion comparisons by model", ("Tested model", "Player", "Trades", "Mean after costs (bps/trade)", "Verdict"), entries)
    return out.report(source)


def earlier_forecast(log, receipt):
    closed = re.search(r"^  Klaar: (\d+) van (\d+) trades hebben nu een voorspelling van TimesFM\.", log, re.M)
    if not closed or int(closed[1]) > int(closed[2]):
        return None
    out = Findings()
    out.fact("Trades with a TimesFM forecast", int(closed[1]), lead=True)
    out.fact("Replay trades", int(closed[2]), lead=True)
    if int(closed[2]):
        out.fact("Forecast coverage", share(int(closed[1]) / int(closed[2])))
    return out.report(receipt)


def fit_report(log, receipt):
    out = Findings()
    if learned := re.search(r"^Geleerd van ([\d-]+) tot ([\d-]+): (\d+) trades, plus (\d+) om op tijd te stoppen", log, re.M):
        out.fact("Fitting window", f"{learned[1]} to {learned[2]}")
        out.fact("Training trades", int(learned[3]), lead=True)
        out.fact("Early-stopping trades", int(learned[4]))
    if tested := re.search(r"^Getest van ([\d-]+) tot ([\d-]+): (\d+) trades die het model nooit heeft gezien", log, re.M):
        out.fact("Held-out test window", f"{tested[1]} to {tested[2]}")
        out.fact("Unseen test trades", int(tested[3]), lead=True)
    if forecast := re.search(r"^TimesFM als invoer: bij (\d+%) van de testtrades bekend", log, re.M):
        out.fact("TimesFM present in test trades", forecast[1])
    if verdict := re.search(r"^  Winst na kosten in beide helften, met minstens (\d+) trades per helft: (ja|nee)", log, re.M):
        out.fact("Profitable after costs in both halves", ("Yes" if verdict[2] == "ja" else "No") + f" (minimum {verdict[1]} trades per half)")
    return out.report(receipt)
