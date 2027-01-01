"""The one place for the Engine's folders and code lists, so the Engine runs from any drive or folder (C:, D:,
E:, F:...) and a later file move edits this file instead of every caller.

Every folder follows from where the code sits: the bot folder is this file's parent's parent, the desk the folder
around it. The paths are relative to the engine directory. Data on another drive: make the bot
folder's `data` a junction to it (mklink /J data F:\\...\\data); every reader, the frozen round copy and the workers
then follow it with no setting, so the Engine never has two data folders.

A moved file keeps every code key: the hashers (auto_train, replay_store,
scheduler.consumer_code, manifest.sha256) read code_bytes/real_file, which follow PATH_ALIAS and never hash a shim."""
from __future__ import annotations

from pathlib import Path

BOT = Path(__file__).resolve().parents[1]
BOT_DIRS = ("data", "logs", "state", "models")   # inside the bot folder
DESK_DIRS = {"backups": "backups", "round_code": "round-code", "spool": "b175-main/worker/spool"}   # beside it
BOT_NAME = "Open-Trading-Engine"   # the bot folder's name in the desk (a worker release only knows its spool)


def bot_of(path: str | Path) -> Path:
    """Find the nearest bot folder above a code file."""
    found = next((p for p in Path(path).resolve().parents if (p / "tools" / "paths.py").is_file()), None)
    if found is None:
        raise FileNotFoundError(f"no bot folder (a parent with tools/paths.py) above {path}")
    return found


def desk(root: Path = BOT) -> Path:
    return Path(root).resolve().parent


def folder(name: str, root: Path = BOT) -> Path:
    return Path(root) / name if name in BOT_DIRS else desk(root) / DESK_DIRS[name]


def at_desk(root: Path, value) -> Path:
    """A path from state/worker_farm.json: a relative one is under the desk; today's absolute ones stay as they are."""
    return desk(root) / str(value)


def bot_beside(spool) -> Path:
    """The bot folder of the desk that holds this spool (<desk>/b175-main/worker/spool)."""
    return Path(spool).parents[len(Path(DESK_DIRS["spool"]).parts) - 1] / BOT_NAME


# A Compass round replays only its ranked coin-months. Its table ends like this; whoever takes the newest table skips it.
SHORT_TABLE = "_compass.csv.gz"

# Hash legacy paths with the bytes of their current files so moving a file preserves its code key.
PATH_ALIAS: dict = {
    "dashboard_activity.py": "dashboard/activity.py",
    "dashboard_data.py": "dashboard/data.py",
    "dashboard_server.py": "dashboard/server.py",
    "tools/training_page.py": "dashboard/training_page.py",
    "tray.py": "dashboard/tray.py",
    "tools/fill_sim.py": "engine/demo/fill_sim.py",
    "tools/paper_lab.py": "engine/demo/paper_lab.py",
    "announcements.py": "engine/market/announcements.py",
    "tools/b275_strategies.py": "engine/strategies/b275_strategies.py",
    "tools/binance_candles.py": "engine/market/binance_candles.py",
    "tools/channel_breakout.py": "engine/strategies/channel_breakout.py",
    "tools/cmom.py": "engine/strategies/cmom.py",
    "tools/coinalyze.py": "engine/market/coinalyze.py",
    "tools/collect_liquidations.py": "engine/market/collect_liquidations.py",
    "tools/collect_options.py": "engine/market/collect_options.py",
    "tools/daily_freshness.py": "engine/market/daily_freshness.py",
    "tools/download_binance.py": "engine/market/download_binance.py",
    "tools/entry_signals.py": "engine/strategies/entry_signals.py",
    "tools/extra_inputs.py": "engine/market/extra_inputs.py",
    "tools/news.py": "engine/market/news.py",
    "tools/okx_listings.py": "engine/market/okx_listings.py",
    "tools/opposite_exit.py": "engine/strategies/opposite_exit.py",
    "tools/random_entry.py": "engine/strategies/random_entry.py",
    "tools/refresh_daily.py": "engine/market/refresh_daily.py",
    "tools/signal_trace.py": "engine/strategies/signal_trace.py",
    "auto_train.py": "engine/learning/auto_train.py",
    "tools/adaptation.py": "engine/learning/adaptation.py",
    "tools/adaptive_exit.py": "engine/learning/adaptive_exit.py",
    "tools/add_timesfm.py": "engine/learning/add_timesfm.py",
    "tools/attribution.py": "engine/learning/attribution.py",
    "tools/backtest.py": "engine/learning/backtest.py",
    "tools/bench.py": "engine/learning/bench.py",
    "tools/blend.py": "engine/learning/blend.py",
    "tools/boosters.py": "engine/learning/boosters.py",
    "tools/bootstrap.py": "engine/learning/bootstrap.py",
    "tools/champion_test.py": "engine/learning/champion_test.py",
    "tools/checks.py": "engine/learning/checks.py",
    "tools/cow_estimate.py": "engine/learning/cow_estimate.py",
    "tools/cycle.py": "engine/learning/cycle.py",
    "tools/demo_feedback.py": "engine/learning/demo_feedback.py",
    "tools/drift_watch.py": "engine/learning/drift_watch.py",
    "tools/entry_search.py": "engine/learning/entry_search.py",
    "tools/entry_study.py": "engine/learning/entry_study.py",
    "tools/evidence.py": "engine/learning/evidence.py",
    "tools/evolve.py": "engine/learning/evolve.py",
    "tools/experience.py": "engine/learning/experience.py",
    "tools/factorial.py": "engine/learning/factorial.py",
    "tools/final_exam.py": "engine/learning/final_exam.py",
    "tools/fragility.py": "engine/learning/fragility.py",
    "tools/frozen_round.py": "engine/learning/frozen_round.py",
    "tools/holdout.py": "engine/learning/holdout.py",
    "tools/inposition.py": "engine/learning/inposition.py",
    "tools/input_months.py": "engine/learning/input_months.py",
    "tools/learning_round.py": "engine/learning/learning_round.py",
    "tools/ledger.py": "engine/learning/ledger.py",
    "tools/loss_review.py": "engine/learning/loss_review.py",
    "tools/loss_tests.py": "engine/learning/loss_tests.py",
    "tools/manifest.py": "engine/learning/manifest.py",
    "tools/market_hypotheses.py": "engine/learning/market_hypotheses.py",
    "tools/missed_signals.py": "engine/learning/missed_signals.py",
    "tools/model_eval.py": "engine/learning/model_eval.py",
    "tools/model_register.py": "engine/learning/model_register.py",
    "tools/online_forest.py": "engine/learning/online_forest.py",
    "tools/outcomes.py": "engine/learning/outcomes.py",
    "tools/paper_experiments.py": "engine/learning/paper_experiments.py",
    "tools/practice_world.py": "engine/learning/practice_world.py",
    "tools/refit_policy.py": "engine/learning/refit_policy.py",
    "tools/replay_store.py": "engine/learning/replay_store.py",
    "tools/research_batches.py": "engine/learning/research_batches.py",
    "tools/research_report.py": "engine/learning/research_report.py",
    "tools/retrain_requests.py": "engine/learning/retrain_requests.py",
    "tools/robustness.py": "engine/learning/robustness.py",
    "tools/rule_test.py": "engine/learning/rule_test.py",
    "tools/scheduler.py": "engine/learning/scheduler.py",
    "tools/situation_map.py": "engine/learning/situation_map.py",
    "tools/three_level.py": "engine/learning/three_level.py",
    "tools/train_agent.py": "engine/learning/train_agent.py",
    "tools/train_all_strategies.py": "engine/learning/train_all_strategies.py",
    "tools/train_entry_model.py": "engine/learning/train_entry_model.py",
    "tools/train_nn.py": "engine/learning/train_nn.py",
    "tools/train_report.py": "engine/learning/train_report.py",
    "tools/training_events.py": "engine/learning/training_events.py",
    "tools/training_input_coverage.py": "engine/learning/training_input_coverage.py",
    "tools/tune.py": "engine/learning/tune.py",
    "tools/walk_forward.py": "engine/learning/walk_forward.py",
    "tools/worker_farm/__init__.py": "workers/__init__.py",
    "tools/worker_farm/adaptive_work.py": "workers/adaptive_work.py",
    "tools/worker_farm/booster_work.py": "workers/booster_work.py",
    "tools/worker_farm/controller.py": "workers/controller.py",
    "tools/worker_farm/entry_work.py": "workers/entry_work.py",
    "tools/worker_farm/fold_work.py": "workers/fold_work.py",
    "tools/worker_farm/forest_work.py": "workers/forest_work.py",
    "tools/worker_farm/launcher.py": "workers/launcher.py",
    "tools/worker_farm/parity_work.py": "workers/parity_work.py",
    "tools/worker_farm/prefect_bridge.py": "workers/prefect_bridge.py",
    "tools/worker_farm/publish.py": "workers/publish.py",
    "tools/worker_farm/release.py": "workers/release.py",
    "tools/worker_farm/replay_work.py": "workers/replay_work.py",
    "tools/worker_farm/resources.py": "workers/resources.py",
    "tools/worker_farm/runner.py": "workers/runner.py",
    "tools/worker_farm/rows_work.py": "workers/rows_work.py",
    "tools/worker_farm/fit_work.py": "workers/fit_work.py",
    "tools/worker_farm/selector_work.py": "workers/selector_work.py",
    "tools/worker_farm/spool.py": "workers/spool.py",
    "tools/worker_farm/table_work.py": "workers/table_work.py",
    "tools/worker_farm/timesfm_work.py": "workers/timesfm_work.py",
    "tools/worker_farm/training.py": "workers/training.py",
    "tools/worker_farm/trigger.py": "workers/trigger.py",
    "tools/worker_farm/tune_work.py": "workers/tune_work.py",
    "analyst.py": "engine/strategies/analyst.py",
    "assist.py": "engine/decisions/assist.py",
    "config.py": "engine/core/config.py",
    "executor.py": "engine/execution/executor.py",
    "filter.py": "engine/strategies/filter.py",
    "live_inputs.py": "engine/market/live_inputs.py",
    "log_io.py": "engine/core/log_io.py",
    "logger.py": "engine/core/logger.py",
    "okx_client.py": "engine/market/okx_client.py",
    "okx_pacing.py": "engine/market/okx_pacing.py",
    "risk.py": "engine/risk/risk.py",
    "runlock.py": "engine/core/runlock.py",
    "scanner.py": "engine/strategies/scanner.py",
    "scanner_analyst.py": "engine/strategies/scanner_analyst.py",
    "scout.py": "engine/strategies/scout.py",
    "sizing.py": "engine/decisions/sizing.py",
    "state.py": "engine/core/state.py",
    "stream.py": "engine/market/stream.py",
    "tools/executable.py": "engine/decisions/executable.py",
    "tools/strategy_selector.py": "engine/decisions/strategy_selector.py",
    "trade_history.py": "engine/execution/trade_history.py"
}
SHIM_MARKER = b"# Generated by tools/move_modules.py (B356)."   # First line of a compatibility shim.


def real_file(path) -> Path:
    """The file to hash for path: a move shim resolves through PATH_ALIAS to the moved file; a shim that no alias covers,
    or an alias to another shim, raises ValueError, so a key never hashes a shim. A missing file is returned as is."""
    path = Path(path)
    try:
        with open(path, "rb") as f:
            if f.read(len(SHIM_MARKER)) != SHIM_MARKER:
                return path
    except OSError:
        return path
    p = path.absolute().as_posix()
    for old, new in PATH_ALIAS.items():
        if p.endswith("/" + old):
            moved = Path(p[:-len(old)]) / new
            if real_file(moved) == moved:
                return moved
    raise ValueError(f"{path} is a generated move shim with no PATH_ALIAS entry to its moved file")


def code_bytes(root, name: str) -> bytes:
    """Hash the real file in this checkout, following its shim when the module has moved."""
    return real_file(Path(root) / name).read_bytes()

REPLAY_PREFILTER_SOURCE = "engine/learning/replay_prefilter.rs"
REPLAY_PREFILTER_DLL = "engine/learning/replay_prefilter.dll"
REPLAY_PREFILTER_DLL_SIZE = 901632
REPLAY_PREFILTER_DLL_SHA256 = "8897af0e9088a732591d30d36d5fa4db2c8c01536363497a2cf3a2f37c933d43"

# Map compatible code fingerprints so existing results can be reused.
PROVEN_EQUAL = {
    "73b6264f9b6fbf5fa58abe90a012defefadaf02c9104ee3ff2732db1e164acad":
        "a5be56e4ba4e53040635de54accaa8ebe1e780fba71d223c2222dece659fee5f",   # replay trades
    "888b76f3d47aaa7df195894185426964f3428b8af932bc703caf6bb243af7598":
        "42960e3951a33cd33c9c16be1e5eb56c2562391946fbd6a6606ca0603ad59d18",   # replay
    "e9a6f3fbf15044c23f8f3b05fb5693befc7cb6ef761bb5997deb5c14f7ca5af5":
        "b66b8a24ff3aec974f882777583d69907d2e2f072fe299dca4a3ec187641f0be",   # exit outcomes
    # Moving the cohort planner does not change the replay part it selects.
    "98492366a1a5e7caa35f9af941bc5443486380b25bcfb477fca5894b8615adef":
        "1e211a0a471588b24dc398177373634a8ff010a01d1efd981e6aad057e607eb1",   # old years
    # The displayed winners list does not change replay parts.
    "c00aba8dac9ad16964e02766869d73b297a9aca22b1d9436ad698a9c12c10d8b":
        "f69bb3e0aa48ebe3a3f11ce742f8425e8c09dc117416ca827a130b0c213e6a4a",   # old years
    # New strategies get separate history parts.
    "ce0af24ae98500d4a7587b0b5504c7bd4107fb79b03fa015eb4db610994ed0c4":
        "f69bb3e0aa48ebe3a3f11ce742f8425e8c09dc117416ca827a130b0c213e6a4a",   # old years
    # Exam repairs leave the historical cache outside the frozen round.
    "5b874cf0f3d9f224153932d82ef92137a945cbc70228cd75e76edeb47e759bd2":
        "f69bb3e0aa48ebe3a3f11ce742f8425e8c09dc117416ca827a130b0c213e6a4a",   # old years
    # The additional entry filter applies only to the winners list and decision.
    "2a5dfc1d1296c452a60fd18e7755820813ccf98dcdc518c28e19f58b7b63f471":
        "f69bb3e0aa48ebe3a3f11ce742f8425e8c09dc117416ca827a130b0c213e6a4a",   # old years
    "0ec1e24e0fc0be16bb90b4acd2468a5962dad55ff1cbc0dccc88a25cd926785a":
        "a5b0cc054483e3a75d8d312cc3ac37cabc2ed29ad80101064bc9328d7b5fbbf1"}   # old years of the new strategies

# what defines the model's inputs and the trainer: a change in one of these starts a round by itself (auto_train.CODE)
CODE = ("assist.py", "engine/market/input_registry.py", "engine/market/gold_extension.py",
        "engine/market/board_h6_archive.py",
        "engine/strategies/model_entries.py", "engine/strategies/researched_rules.py",
        "engine/strategies/cmom.py", "engine/strategies/channel_breakout.py", "tools/rule_test.py", "tools/b275_strategies.py", "tools/backtest.py", "tools/extra_inputs.py", "tools/add_timesfm.py",
        "tools/train_entry_model.py", "tools/train_all_strategies.py", "tools/champion_test.py", "tools/boosters.py",
        "tools/online_forest.py", "tools/holdout.py", "tools/walk_forward.py", "tools/tune.py",
        "tools/replay_store.py",   # The replay trade code lives here.
        # What makes the trades and their costs, so a change there starts a round too (before, the replay only
        # re-keyed them at the next round): the stops and the Cow lock, the exit rules and defaults, the signals, costs
        "risk.py", "config.py", "analyst.py", "scanner_analyst.py", "tools/fill_sim.py",
        # The rest of tools/replay_store.TRADE_CODE (the candle reader, the news blackout, the market filter)
        "tools/binance_candles.py", "announcements.py", "announcements.csv", "filter.py", REPLAY_PREFILTER_SOURCE)
# tools/strategy_selector.py left CODE (a consumer of the round's results, not in replay_store.TRADE_CODE). Its step,
# The selector and the exit-policy consumers have their own source keys, so a change runs only those steps
# In a job (CONSUMERS), never a round or a replay.
LEGACY_CODE = CODE + ("tools/strategy_selector.py",)   # The definition the rounds before stored their fingerprint under
# Decision code shared with the desktop selector.
COMPASS_WORKER_CODE = (
    "engine/decisions/round_decision.py",
    "engine/learning/exit_choice.py",
    "engine/learning/exit_evidence.py",
    "engine/learning/strategy_registry.py",
)
# Pin the policy and its evidence independently of the historical trade cache.
# The selector and factorial implementations also have legacy consumer keys.
# Read by the registry and the replay. Not in the key of the old strategies' saved parts: fit_history.key adds them for the new ones.
OWN_STRATEGY_CODE = ("engine/strategies/new_rules.py", "engine/market/new_inputs.py")
COMPASS_CODE = COMPASS_WORKER_CODE + OWN_STRATEGY_CODE + (
    "engine/decisions/strategy_selector.py",
    "engine/learning/compass_backend.py",
    "engine/learning/compass_comparison.py",
    "engine/learning/compass_exam.py",
    "engine/learning/paired_exam.py",
    "engine/learning/paired_preparation.py",
    "engine/learning/research_accounts.py",
    "engine/demo/paper_lab.py",
    "engine/learning/fit_history.py",
    "engine/learning/lessons.py",
    "engine/learning/teaching.py",
    "engine/core/exam_lock.py", "engine/decisions/approved.py", "engine/decisions/engine_policy.py", "engine/learning/engine_model.py",
    "engine/learning/engine_exam.py", "engine/learning/engine_incumbent.py", "engine/learning/engine_round.py", "engine/learning/trade_log.py", "engine/learning/engine_criteria.md",
    "engine/decisions/evidence.py", "engine/decisions/portfolio.py", "engine/learning/engine_adaptive.py", "engine/learning/engine_criteria_4.md", "engine/learning/engine_criteria_5.md", "engine/learning/engine_criteria_7.md", "engine/learning/engine_criteria_9.md", "engine/learning/engine_criteria_10.md", "engine/learning/engine_compare.py", "engine/learning/discovery.py", "engine/learning/inventor.py",
    "engine/learning/CRITERIA-8.md", "engine/market/hmm.py",
    "engine/backtest/engine.py", "engine/backtest/bars.py", "engine/backtest/qualify.py", "engine/backtest/blocks.rs", "engine/backtest/book.rs", "engine/backtest/deep_search.rs", "engine/backtest/lib.rs",
    "engine/market/features.py", "engine/market/feature_hours.py", "engine/market/time_gate.py", "engine/market/feature_names.json", "engine/market/not_the_same_coin.json", "engine/market/kinds.json", "engine/market/market_store.py",
    "engine/strategies/catalog.py", "engine/strategies/catalog.json",
    "engine/learning/compass_exit_opt.py",
    "engine/learning/compass_exit_path.py",
    "engine/learning/compass_exit_round.py",
    "engine/learning/compass_exit_store.py",
    "engine/learning/compass_native_path.py",
    "engine/learning/compass_exit_capture.py",
    "engine/learning/compass_comparison_path.py",
    "engine/learning/compass_compute.py",
    "engine/learning/compass_compute.rs",
    "engine/learning/compass_position.py",
    "engine/learning/compass_position_round.py",
    "engine/learning/compass_cmom.py",
    "engine/market/cmom_daily.py",
    "engine/learning/compass_windows.py",
    "engine/learning/compass_preflight.py",
    "engine/learning/compass_producer_inputs.py",
    "engine/learning/compass_round.py",
    "engine/learning/training_store.py",
    "engine/learning/scheduler_store.py",
    "tools/desk_db.py",
    "workers/attempt_store.py",
    "engine/learning/compass_report.py",
    "engine/learning/compass_replay.py",
    "engine/strategies/compass_signals.py",
    "engine/learning/compass_feedback.py",
    "engine/learning/compass_publication.py",
    "engine/learning/demo_selector_rows.py",
    "engine/learning/experiment_memory.py",
    "engine/learning/factorial.py",
    "engine/learning/paired_exits.py",
    "engine/learning/round_booster.py",
    "engine/learning/round_feedback.py",
    "engine/learning/strategy_choices.py",
    "engine/learning/strategy_tuning.py",
    "engine/demo/round_accounts.py",
    "engine/demo/compass_journal.py",
    "tools/bootstrap.py",
    "tools/demo_feedback.py",
    "tools/entry_search.py",
    "tools/entry_study.py",
    "tools/evidence.py",
    "tools/executable.py",
    "engine/risk/limits.py",
    "tools/ledger.py",
    "tools/loss_review.py",
    "tools/loss_tests.py",
    "tools/outcomes.py",
    "tools/paper_experiments.py",
    "tools/scheduler.py",
)
CODE += COMPASS_CODE
AGENT_CODE = ("tools/practice_world.py", "tools/train_agent.py")   # a change here can check the agents without a full round
# A selector_refit job tracks the legacy consumers under their original names.
# Compass also depends on the selector and factorial implementations above.
CONSUMERS = ("tools/adaptive_exit.py", "tools/inposition.py", "tools/strategy_selector.py",
             "tools/factorial.py")   # The factorial comparison reads the outcomes and selector results.
# The code that makes the replay's trades (tools/replay_store.TRADE_CODE)
TRADE_CODE = ("tools/replay_store.py", "tools/backtest.py", "tools/train_entry_model.py", "tools/fill_sim.py",
              "tools/binance_candles.py", "tools/b275_strategies.py", "tools/holdout.py", "assist.py", "announcements.py",
              "announcements.csv", "analyst.py", "scanner_analyst.py", "filter.py", "risk.py", "config.py",
              "tools/extra_inputs.py", "engine/market/input_registry.py", "engine/market/gold_extension.py",
              "engine/market/board_h6_archive.py",
              "engine/strategies/model_entries.py", "engine/strategies/researched_rules.py", "engine/strategies/cmom.py", "engine/strategies/channel_breakout.py", REPLAY_PREFILTER_SOURCE)
# This includes coordinator transport (compass_inputs.py) without keying any cache on it.
CODE_DIRS = ('tools', 'dashboard', 'engine', 'workers')  # Folders included in the frozen round

# What a worker release carries (tools/worker_farm/release.py)
WORKER_ALLOWLIST = COMPASS_WORKER_CODE + OWN_STRATEGY_CODE + (
    "analyst.py",
    "announcements.csv",
    "announcements.py",
    "assist.py",
    "engine/market/input_registry.py",
    "engine/market/source_links.py",   # Imported by live_inputs.py
    "engine/market/gold_extension.py",
    "engine/market/board_h6_archive.py",
    "engine/learning/exam_window.py",   # Imported by packaged learning modules
    "engine/learning/compass_compute.py",  # Imported by frozen_round for optional CPU kernels.
    "engine/learning/learned_loop.py",
    "engine/learning/training_store.py",
    "engine/learning/scheduler_store.py",
    "workers/attempt_store.py",
    "auto_train.py",
    "config.py",
    "dashboard_data.py",
    "dashboard/training_page.py",   # Imported by dashboard/data.py for the training summary.
    "dashboard/training_findings.py",
    "dashboard/training_replay_findings.py",
    "engine/demo/compass_journal.py",   # Imported by dashboard/data.py.
    "filter.py",
    "live_inputs.py",
    "okx_client.py",
    "okx_pacing.py",
    "requirements-agent.txt",
    "requirements.txt",
    "risk.py",
    "runlock.py",
    "log_io.py",
    "scanner_analyst.py",
    "state.py",
    "tools/__init__.py",
    "tools/adaptation.py",   # Import used by situation_map on the adaptive-exit lane.
    "tools/adaptive_exit.py",   # adaptive_exit_part
    "tools/add_timesfm.py",   # Module-level import of learning_round.
    "engine/strategies/model_entries.py",
    "engine/strategies/researched_rules.py",
    "engine/strategies/cmom.py",
    "engine/strategies/channel_breakout.py",
    "tools/b275_strategies.py",   # Module-level import of backtest.
    "tools/backtest.py",
    REPLAY_PREFILTER_SOURCE,
    "tools/bench.py",
    "tools/boosters.py",   # booster_fit
    "tools/binance_candles.py",
    "tools/bootstrap.py",
    "tools/checks.py",   # Module-level import of auto_train (reached from rule_test.py:379).
    "tools/desk_db.py",   # Imported by bench and dashboard readers.
    "tools/champion_test.py",   # Imports used by walk_forward on the fold lane.
    "tools/download_binance.py",
    "tools/entry_search.py",
    "tools/entry_signals.py",
    "tools/entry_study.py",
    "tools/evidence.py",
    "tools/executable.py",
    "engine/risk/limits.py",
    "tools/evolve.py",   # Import used by strategy_selector on the selector-fit lane.
    "tools/experience.py",
    "tools/extra_inputs.py",
    "tools/fill_sim.py",
    "tools/frozen_round.py",   # Code hashes read a frozen job's copy (identity on a desktop)
    "tools/holdout.py",
    "tools/learning_round.py",
    "tools/loss_review.py",
    "tools/manifest.py",
    "tools/market_hypotheses.py",
    "tools/news.py",
    "tools/online_forest.py",
    "tools/outcomes.py",
    "tools/paths.py",   # The folders and code lists auto_train, scheduler and the worker farm import
    "tools/refit_policy.py",   # Dependency of the automatic learning round and trainer.
    "tools/replay_store.py",
    "tools/retrain_requests.py",   # Module-level import of evolve.
    "tools/rule_test.py",
    "tools/scheduler.py",   # Module-level import of auto_train (reached from rule_test.py:379).
    "tools/situation_map.py",   # adaptive_exit_part
    "tools/strategy_selector.py",   # selector_fit
    "tools/train_all_strategies.py",
    "tools/train_entry_model.py",
    "tools/train_report.py",
    "tools/tune.py",
    "tools/walk_forward.py",   # walk_forward_fold
    "tools/worker_farm/__init__.py",
    "tools/worker_farm/adaptive_work.py",   # adaptive_exit_part
    "tools/worker_farm/booster_work.py",   # booster_fit
    "tools/worker_farm/controller.py",
    "tools/worker_farm/entry_work.py",
    "tools/worker_farm/fold_work.py",   # walk_forward_fold
    "tools/worker_farm/forest_work.py",   # forest_fit
    "tools/worker_farm/launcher.py",   # One persistent launcher per worker computer
    "workers/pool_entry.py",   # Desktop launcher handover through verified Pool Sync releases
    "workers/second_check.py",   # imported by controller and table_work; only the coordinator runs it
    "tools/worker_farm/parity_work.py",   # Independent warm-cache parity checks
    "tools/worker_farm/prefect_bridge.py",
    "tools/worker_farm/publish.py",   # Trigger's publisher import in the sealed-input runner
    "tools/worker_farm/release.py",
    "tools/worker_farm/replay_work.py",
    "tools/worker_farm/resources.py",
    "tools/worker_farm/runner.py",
    "tools/worker_farm/rows_work.py",   # outcome_rows
    "tools/worker_farm/fit_work.py",   # the old years' coin-months, and what fit_history.coin runs on
    "engine/learning/compass_backend.py",
    "engine/learning/compass_cmom.py",
    "engine/learning/compass_producer_inputs.py",
    "engine/learning/compass_replay.py",
    "engine/learning/compass_windows.py",
    "engine/learning/experiment_memory.py",
    "engine/learning/fit_history.py",
    "engine/learning/ledger.py",
    "engine/learning/paired_exits.py",
    "engine/learning/round_booster.py",
    "engine/learning/strategy_tuning.py",
    "engine/market/cmom_daily.py",
    "engine/strategies/compass_signals.py",
    "tools/worker_farm/selector_work.py",   # selector_fit
    "tools/worker_farm/spool.py",
    "tools/worker_farm/table_work.py",   # Replay table parts on the desktops
    "tools/worker_farm/timesfm_work.py",   # TimesFM forecasts on the desktops
    "tools/worker_farm/training.py",
    "tools/worker_farm/trigger.py",   # Verify and sync the sealed input generation on each desktop
    "tools/worker_farm/tune_work.py",   # optuna_tune
    "tools/worker_farm/worker_entry.py",   # The stable entry each desk's task starts
)

# Workers need each legacy launcher and its aliased implementation.
WORKER_ALLOWLIST += tuple(new for old, new in PATH_ALIAS.items() if old in WORKER_ALLOWLIST)
