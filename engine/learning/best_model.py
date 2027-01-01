"""The best model so far: one small file that names a finished round. A round's model takes its place only when the
exam on the unseen months proves it better, by a rule that is fixed here before the round starts. The old best stays in
the file's list and can be put back. What trades with real money is not decided here: nothing in this file is read by it.

    .venv\\Scripts\\python.exe -m engine.learning.best_model back <round id>    an earlier best model back in its place
"""
import json
from pathlib import Path

from engine.core.state import atomic_write
from engine.learning import comparison_costs, evidence

HOME = Path("logs/training/compass/best.json")


def read(root):
    """{} when no model has ever passed."""
    try:
        return json.loads((Path(root) / HOME).read_bytes())
    except FileNotFoundError:
        return {}


def write(root, best):
    atomic_write(Path(root) / HOME, json.dumps(best, indent=1, sort_keys=True))   # one file, replaced whole: one best


def judge(exam, performance):
    """Only a model that made money itself over all the unseen months, after the round's costs, and that the exam calls an
    "improvement" replaces: better by more than luck (compass_report.performance is the one definition). The bar is the best
    model so far; when there is none, or it could not sit this exam, the plain strategies."""
    best = exam["arms"]["best"]
    bar, verdict = (("the best model so far", best["verdict"]) if "verdict" in best else
                    (f"the plain strategies ({best['reason']})", performance["verdict"]))
    own = performance["model"]
    replaces = own["net_bps"] > 0 and verdict == "improvement"
    months = "exam" if exam.get("looks", {}).get("seen") else "unseen"
    made = f"Over the {months} months it made {own['net_bps']:+,.0f} bps after costs in {own['trades']:,} trades."
    return {"bar": bar, "against_the_bar": verdict, "replaces": replaces,
            "said": f"The new model is proven better than {bar} and is now the best model. {made}" if replaces
                    else f"The new model is not good enough{'; the old one stays' if 'verdict' in best else ''}. {made} Against {bar}: {verdict}."}


def barred(verdict):
    """A research round is judged like any other and then never replaces: its costs are partly estimates."""
    from engine.learning.research_accounts import BARRED

    said = verdict["said"].replace("is proven better than", "did better than").replace(" and is now the best model", "")
    return {**verdict, "replaces": False, "said": f"{said} {BARRED}"}


def judge_paired(paired):
    if paired.get("mode") == comparison_costs.MODE or comparison_costs.PIN in paired.get("source", {}):
        why = comparison_costs.NOTICE
        if paired["status"] != "complete":
            why = f"The paired simulation is incomplete. {why}"
        return {"bar": "simulation", "against_the_bar": "simulation", "replaces": False, "said": why}
    benchmark = paired["selection"]["benchmark"]
    bar = "the best model so far" if benchmark == "best" else "the plain strategies"
    parity = paired.get("demo_parity", {})
    if parity.get("status") != "verified":
        why = parity.get("reason", "Demo parity is unverified for this paired exam.")
        if paired["status"] != "complete":
            why = f"The paired account exam is incomplete. {why}"
        return {"bar": bar, "against_the_bar": "unverified Demo parity", "replaces": False, "said": why}
    winner = paired["selection"]["winner"]
    if winner:
        net = paired["final"][winner]["net_usd"]
        return {"bar": bar, "against_the_bar": "improvement", "replaces": True,
                "said": f"Arm {winner} made ${net:,.2f} after costs and beat {bar} and the other arm by more than luck."}
    return {"bar": bar, "against_the_bar": "insufficient evidence", "replaces": False,
            "said": ("The paired account exam is incomplete. See the report for the missing evidence."
                     if paired["status"] != "complete"
                     else "Neither arm met every requirement for promotion over the twelve months.")}


def incumbent(best):
    return {key: best[key] for key in ("round_id", "chosen_on")} if best else {}


def can_replace(report):
    exam = report.get("exam") or {}
    if (comparison_costs.is_simulation(report) or report.get("research") or not exam.get("verdict", {}).get("replaces")
            or exam.get("looks", {}).get("seen")):
        return False
    paired = exam.get("paired")
    if paired is None:
        return "paired_source" not in report   # already completed rounds predate account replay
    if paired.get("demo_parity", {}).get("status") != "verified":
        return False
    selection = paired["selection"]
    winner = selection["winner"]
    return (paired["status"] == "complete" and not paired["gaps"] and exam["looks"]["fresh"]
            and paired["window"] == exam["window"] and paired["seed"] == report["model_version"]
            and paired["source"] == report.get("paired_source")
            and len(paired["months"]) == 12 and all(row["status"] == "complete" for row in paired["months"].values())
            and winner in ("A", "B")
            and paired.get("selected_version") == list(paired["months"].values())[-1]["policies"][winner]
            and (paired["final"][winner]["net_usd"] or 0) > 0
            and all(selection["comparisons"][f"{winner}/{against}"]["passes"]
                    for against in (selection["benchmark"], "B" if winner == "A" else "A")))


def settle(root, folder):
    """Act on the round's frozen verdict, after its Demo account exists. Safe to repeat after a kill."""
    report = json.loads((Path(folder) / "report.json").read_bytes())
    if comparison_costs.is_simulation(report):
        return
    exam = report.get("exam") or {}
    best = read(root)
    still_current = "paired" not in exam or report.get("paired_incumbent") == incumbent(best)
    if still_current and can_replace(report) and best.get("round_id") != Path(folder).name:
        write(root, {"round_id": Path(folder).name, "since_ms": report["completed_ms"],
                     "chosen_on": exam.get("window") or report["windows"]["evaluation"], "demo_account": report["paper_account_id"],
                     "learn_on": "paired" not in exam and bool(exam.get("learning_on", {}).get("yes")),
                     "before": ([{name: value for name, value in best.items() if name != "before"}] if best else [])
                               + best.get("before", [])})


def put_back(root, round_id):
    """An earlier best model back in its place. The one it replaces goes to the front of the list."""
    best = read(root)
    old = next((item for item in best.get("before", []) if item["round_id"] == round_id), None)
    if old is None:
        raise ValueError("that round was never the best model")
    write(root, {**old, "before": [{name: value for name, value in best.items() if name != "before"}]
                 + [item for item in best["before"] if item is not old]})


def lines(report, best):
    """What the round did, in five plain lines. best: the file as it will stand after this round."""
    exam, history = report.get("exam") or {}, report.get("fit_history")
    lo, hi = exam.get("window") or report["windows"]["evaluation"]
    spans = [(lo, hi)] + ([(lo, exam["half_ms"]), (exam["half_ms"], hi)] if exam.get("half_ms") else [])

    def weekly(arm):   # the whole exam, then its two halves, each in bps per week
        nets = [arm["net_bps"]] + [half["net_bps"] for half in arm.get("halves", ())]
        said = [f"{net / max(1, (b - a) // evidence.WEEK_MS):+.0f}" for net, (a, b) in zip(nets, spans)]
        return said[0] + (f" (first half {said[1]}, second half {said[2]})" if len(said) == 3 else "")

    scores = "; ".join(f"{exam['names'][name]} {weekly(arm)}" for name, arm in exam.get("arms", {}).items() if "net_bps" in arm)
    verdict = exam.get("verdict") or {"said": "No exam was taken."}
    learned = report.get("lessons") or {}
    weeks = "weeks" if exam.get("looks", {}).get("seen") else "unseen weeks"
    scoring = (f"Exam on {(hi - lo) // evidence.WEEK_MS} {weeks}, after the round's own costs, in bps per week: "
               f"{scores or 'no result'}.")
    if paired := exam.get("paired"):
        totals = paired["final"]
        label = ("Two $1,000 accounts, estimated costs" if paired.get("research") else
                 "Paired account simulation" if paired.get("mode") == comparison_costs.MODE else "Paired account exam")
        scoring = (f"{label}: " + "; ".join(f"{name} ${totals[name]['net_usd']:+,.2f}" for name in ("A", "B"))
                   if totals and all(totals[name]["net_usd"] is not None for name in ("A", "B"))
                   else f"{label}: settled dollar totals unavailable.")
    simulation = comparison_costs.is_simulation(report)
    standing = ("Training report only. Promotion is barred." if simulation else
                "Live is unchanged: only Put on Live decides what it follows. "
                + (f"The best model runs in Demo account {best['demo_account']}." if best else "There is no best model."))
    return [f"Learned from {report['fit_rows']:,} trades of the old years" + (f", up to {history['through']}, in {history['trees']:,} trees; "
            f"{len(history['left_out'])} months or coin-months left out." if history else "."),
            f"Lessons of losing markets: {learned.get('found', 0)} found, {learned.get('proven', 0)} proven, {learned.get('used', 0)} usable."
            + (f" On the winners list: {len(rows := learned['winners']['list'])} lines{', won twice, not proven: this can be luck' if rows and not rows[0]['proven'] else ''}." if "winners" in learned else ""),
            scoring,
            verdict["said"] if simulation or verdict.get("replaces") or best else "No model is good enough yet. " + verdict["said"],
            standing]


def main(argv=None):
    import argparse

    from tools.paths import BOT

    parser = argparse.ArgumentParser(description="Put an earlier best model back in its place.")
    parser.add_argument("command", choices=["back"])
    parser.add_argument("round_id")
    parser.add_argument("--root", type=Path, default=BOT)
    args = parser.parse_args(argv)
    put_back(args.root, args.round_id)
    print(f"the best model is round {args.round_id} again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
