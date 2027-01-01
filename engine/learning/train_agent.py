"""Train the learning agent: plain PPO in the practice world (tools/practice_world.py) on one coin.
Read-only: no key, no orders, no internet. The bot never loads the result.

    .venv-agent\\Scripts\\python.exe tools\\train_agent.py          (B124; or "Train the learning agent.bat")
    ... --algo rppo      B35: Recurrent PPO (sb3-contrib) as a challenger of PPO: it remembers the signals before
    ... --algo sac       B36: SAC (stable-baselines3) as a challenger: at each signal it answers a number from -1 to 1;
                         above 0 it takes the trade with that share of the practice world's own position. That size
                         exists only inside the practice world: no bot, no setting and no order ever reads it.

It learns on the months before the test month and is then judged once on the test month, which training never sees,
next to the baseline "always take, always hold" (the rule test's trades), after costs. The agent chooses take or skip,
once per signal: a trade it takes is held until the exit rule ends it, and the trade's whole result is the answer to
that one choice (make_env). Choosing when to close comes back later, once taking works (U-ppo-no-trades.md).
First a known-answer check (known_answer): in a made-up world where every trade wins the agent must learn to take
nearly all, where every trade loses nearly none. If it does not, the set-up is broken: the agent is not trained and
its result is no verdict. Each run has a seed of its own, written in the report.
--symbols and --test-months: it learns on several coins at once (each episode starts on one of
them, at random) and is judged on the newest test months that stay out of the block, every coin in every one of them;
the report gives each coin and month and the total, and the verdicts (beat the baseline, above zero after costs) are
on the total. The round asks for 5 coins and 3 months, with less learning time per agent than before.
Writes models\\rl\\<algo>_<coin>_<time>.zip, .txt and .json: new files every run, and the verdict in
models\\rl\\latest.json (one entry per coin and kind of agent; the dashboard reads it). The newest KEEP agents of
each kind stay there, older ones move to models\\afgevallen\\rl. Learning stops after --max-minutes. The dashboard runs this in every training round.
Needs PyTorch, Stable-Baselines3 and Gymnasium, which live in their own environment, never in the bot's .venv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_output, atomic_write  # noqa: E402   B71: one safe write with the Windows retry
try:
    import requests  # noqa: F401
except ModuleNotFoundError:   # the agent's environment has no requests; the bot code imports it, nothing here calls it
    sys.modules["requests"] = types.ModuleType("requests")
import binance_candles as bc  # noqa: E402
import fill_sim as fs  # noqa: E402
import practice_world as pw  # noqa: E402

MAX_THREADS = 3          # the live bot runs on the same PC
EPISODE_STEPS = 2000     # one episode: from a random signal, at most this many decisions
GAMMA = 0.999            # between one signal and the next
ENT_COEF = 0.01          # a bonus for trying both answers: without one the policy settled on "skip" too soon
CHECK_STEPS = 8192       # the known-answer check: steps in each of its two worlds (a minute or two)
CHECK_SIGNALS = 150      # breakouts in each of them
CHECK_PASS = 0.9         # it must take at least this share where all win, at most 1 - this share where all lose
MAX_MINUTES = 90         # learning stops after this long: with reading and testing, a run ends within about 2 hours
KEEP = 5                 # agents of each kind kept in models/rl
ALGOS = {"ppo": "PPO", "rppo": "Recurrent PPO", "sac": "SAC"}   # file prefix: name; PPO is the agent, the rest challenge it
SHARE_EVERY = 2048       # training steps per number in the report's "share of TAKE" line (PPO's rollout)


def month_add(month: str, k: int) -> str:
    y, m = map(int, month.split("-"))
    y, m = divmod(y * 12 + m - 1 + k, 12)
    return f"{y:04d}-{m + 1:02d}"


def last_month(folder: Path, symbol: str) -> str:
    """The newest month with a monthly 1m file (Binance publishes those only for whole months)."""
    found = bc.files(folder, symbol, "1m")
    if not found:
        raise SystemExit(f"no 1m files for {symbol} in {folder}")
    return time.strftime("%Y-%m", time.gmtime(found[-1][0] / 1000))


def split(folder: Path, symbol: str, test_month: str, train_months: int, rule: str, leverage: int, costs=None):
    """(the world to learn in, the world to judge in). The first ends where the second begins."""
    kw = {"rule": rule, "leverage": leverage, "costs": costs}
    learn = pw.PracticeWorld.from_binance(folder, symbol, month_add(test_month, -train_months), test_month, **kw)
    judge = pw.PracticeWorld.from_binance(folder, symbol, test_month, month_add(test_month, 1), **kw)
    return learn, judge


def squash(obs: List[float]):
    """Inputs of very different sizes (bps, minutes, hours) brought to a few units; fixed, so nothing to save."""
    import numpy as np
    x = np.asarray(obs, dtype=np.float32)
    return np.sign(x) * np.log1p(np.abs(x))


def make_env(world, max_steps: int = 0, random_start: bool = False, sized: bool = False):
    """The practice world as a Gymnasium environment. sized (SAC, B36): the answer is a number from -1 to 1; above 0
    the trade is taken with that share of the world's own position, which is put back when the trade has ended.
    world may be a list of worlds (one per coin): each episode starts on one of them, at random."""
    import gymnasium as gym
    import numpy as np
    given = world if isinstance(world, list) else [world]
    worlds = [w for w in given if w.signals] or given[:1]
    world = worlds[0]
    full = world.position_pct

    class Env(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (len(pw.OBS),), np.float32)
        # practice_world: SKIP/TAKE at a signal (HOLD/CLOSE in a trade, which this environment does not ask)
        action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32) if sized else gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            nonlocal world, full
            super().reset(seed=seed)
            self.left = max_steps
            if len(worlds) > 1:
                world = worlds[int(self.np_random.integers(len(worlds)))]
                full = world.position_pct
            start = int(self.np_random.integers(len(world.signals))) if random_start else 0
            return squash(world.reset(start)), {}

        def step(self, action):
            size = float(np.clip(np.asarray(action, dtype=float).ravel()[0], -1, 1)) if sized else None
            if sized:
                world.position_pct = full * max(size, 0.0)
                action = pw.TAKE if size > 0 else pw.SKIP
            try:
                obs, reward, done, info = world.step(int(action))
                if info["in_trade"]:   # one decision per signal: a taken trade is held until its exit rule ends it
                    obs, more, done, info = world.hold_to_exit()
                    reward += more
            finally:
                world.position_pct = full
            info = {**info, "size": size}
            self.left -= 1
            return squash(obs), float(reward), done, bool(max_steps) and self.left <= 0 and not done, info

    return Env()


def baseline(obs: List[float]) -> int:
    """Always take, always hold: obs[0] says whether a trade is open."""
    return pw.HOLD if obs[0] else pw.TAKE


def known_world(wins: bool, signals: int = CHECK_SIGNALS) -> pw.PracticeWorld:
    """For the known-answer check: made-up candles with a breakout every two hours, and after each one the price
    reaches the target (wins) or the stop (loses) of the fixed exit rule the next minute."""
    t0, first, every = 1_704_067_200_000, 1540, 120   # 1 Jan 2024; the first breakout on day two, as the bot needs
    level, bars = 100.0, []
    for i in range(first + signals * every):
        bars.append({"ts": t0 + i * 60_000, "o": level, "h": level * 1.001, "l": level * 0.999, "c": level, "vol": 10.0})
        k = i - first
        if k >= 0 and k % every == 0:   # the breakout: far above the range of the last bars, on six times the volume
            top = level * 1.009
            bars[-1].update(h=top * 1.001, l=level, c=top, vol=60.0)
            level = top
        elif k >= 0 and k % every == 2:   # the minute after the entry
            bars[-1].update(h=level * 1.03) if wins else bars[-1].update(l=level * 0.92)
    return pw.PracticeWorld(bars, rule="vast", leverage=10)


def decider(model, algo: str = "ppo") -> Callable[[List[float]], int]:
    """For evaluate(): the agent's answer at a signal, HOLD inside a trade. A recurrent agent carries its memory from
    one signal to the next, starting fresh with the pass."""
    import numpy as np
    memory = {"state": None, "start": True, "size": 1.0}

    def decide(obs: List[float]) -> int:
        if obs[0]:
            return pw.HOLD
        if algo == "sac":   # a number from -1 to 1: above 0 take, with that share of the position (evaluate asks size)
            memory["size"] = float(np.asarray(model.predict(squash(obs), deterministic=True)[0]).ravel()[0])
            return pw.TAKE if memory["size"] > 0 else pw.SKIP
        if algo == "rppo":
            act, memory["state"] = model.predict(squash(obs), state=memory["state"],
                                                 episode_start=np.array([memory["start"]]), deterministic=True)
            memory["start"] = False
        else:
            act = model.predict(squash(obs), deterministic=True)[0]
        return int(np.asarray(act).ravel()[0])

    decide.size = lambda: min(max(memory["size"], 0.0), 1.0)   # the share of the position the last TAKE asked for
    return decide


def known_answer(make_model: Callable[[pw.PracticeWorld, int], Any], steps: int = CHECK_STEPS, algo: str = "ppo") -> tuple:
    """(passed, the line for the report). make_model(world, rollout steps) gives a model set up as the real one."""
    shares = []
    for wins in (True, False):
        world = known_world(wins)
        model = make_model(world, min(256, max(32, steps)))
        model.learn(total_timesteps=steps)
        took = evaluate(world, decider(model, algo))["trades"]
        shares.append(took / len(world.signals))
    ok = shares[0] >= CHECK_PASS and shares[1] <= 1 - CHECK_PASS
    return ok, (f"{'passed' if ok else 'FAILED'}: where every trade wins it took {shares[0]:.0%}, where every trade loses "
                f"{shares[1]:.0%} (needed: at least {CHECK_PASS:.0%} and at most {1 - CHECK_PASS:.0%})")


def take_chances(model, world: pw.PracticeWorld) -> List[float]:
    """The agent's chance of TAKE at every signal of this world, from a fresh start there."""
    import numpy as np
    obs = np.asarray([squash(world.reset(k)) for k in range(len(world.signals))], dtype=np.float32)
    tensor, _ = model.policy.obs_to_tensor(obs)
    return model.policy.get_distribution(tensor).distribution.probs[:, pw.TAKE].detach().cpu().numpy().tolist()


def evaluate(world: pw.PracticeWorld, decide: Callable[[List[float]], int]) -> Dict[str, Any]:
    """One pass over the whole world. A decide with .size (SAC) takes each trade with that share of the position."""
    full, sizes = world.position_pct, []
    obs, done, reward, trades = world.reset(), False, 0.0, []
    try:
        while not done:
            act = decide(obs)
            if not obs[0] and act == pw.TAKE and hasattr(decide, "size"):
                sizes.append(decide.size())
                world.position_pct = full * sizes[-1]
            obs, r, done, info = world.step(act)
            reward += r
            if info["closed"]:
                trades.append(info["closed"])
                world.position_pct = full
    finally:
        world.position_pct = full
    n = len(trades)
    return {"signals": len(world.signals), "trades": n,
            "won": sum(t["net_bps"] > 0 for t in trades) / n if n else 0.0,
            "avg_pct": sum(t["net_bps"] for t in trades) / n / 100 if n else 0.0,
            "total": world.balance, "dip": world.worst, "reward": reward,
            "agent_closed": sum(t["reason"] == "agent_close" for t in trades),
            "avg_size": sum(sizes) / len(sizes) if sizes else None}


def test_months(newest: str, train_months: int, n: int = 1) -> List[str]:
    """The n newest test months, oldest first; the agent learns on the train_months before the first of them."""
    return [month_add(newest, k - n + 1) for k in range(n)]


def worlds(folder: Path, coins: List[str], tests: List[str], train_months: int, rule: str, leverage: int, costs=None):
    """(one world to learn in per coin, ending where the first test month begins; (coin, month, world) to judge
    in for every coin and test month). A coin that cannot be read is left out, and said."""
    kw = {"rule": rule, "leverage": leverage, "costs": costs}
    learns, judges = [], []
    for coin in coins:
        try:
            learn = pw.PracticeWorld.from_binance(folder, coin, month_add(tests[0], -train_months), tests[0], **kw)
            judge = [(coin, m, pw.PracticeWorld.from_binance(folder, coin, m, month_add(m, 1), **kw)) for m in tests]
        except Exception as e:  # noqa: BLE001  that coin only
            print(f"  {coin}: left out ({type(e).__name__}: {e})", flush=True)
            continue
        learns.append(learn)
        judges += judge
    return learns, judges


def total(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The sum over every coin and month (each in percent of its own starting balance) and the two verdicts."""
    a, b = sum(r["agent"]["total"] for r in rows), sum(r["base"]["total"] for r in rows)
    trades, base_trades = sum(r["agent"]["trades"] for r in rows), sum(r["base"]["trades"] for r in rows)
    return {"agent_pct": round(a, 3), "baseline_pct": round(b, 3), "trades": trades, "baseline_trades": base_trades,
            "better": trades > 0 and a > b, "above_zero": trades > 0 and a > 0}


def report_many(rows: List[Dict[str, Any]], about: List[str], name: str = "PPO") -> str:
    """Each coin and test month, then the total, and the verdicts on the total."""
    tot = total(rows)

    def line(label: str, r: Dict[str, Any]) -> str:
        return f"  {label:<26}{r['trades']:>7}{r['won']:>7.0%}{r['avg_pct']:>+11.3f}%{r['total']:>+11.2f}%"

    out = [f"LEARNING AGENT ({name}), made {time.strftime('%Y-%m-%d %H:%M')}", *about, "",
           "TEST MONTHS, never seen in training, after costs; total in percent of each one's starting balance.",
           f"  {'':<26}{'trades':>7}{'won':>7}{'per trade':>12}{'total':>12}"]
    for r in rows:
        out += [line(f"{r['coin']} {r['month']} take all", r["base"]), line(f"{r['coin']} {r['month']} agent", r["agent"])]
    out += [f"  TOTAL: the agent {tot['agent_pct']:+.2f}% over {tot['trades']} trades, take every signal "
            f"{tot['baseline_pct']:+.2f}% over {tot['baseline_trades']}", ""]
    if not tot["trades"]:
        out.append("The agent took no trades in the test months: no verdict.")
    else:
        out.append(f"The agent {'beat' if tot['better'] else 'did NOT beat'} take-every-signal on the total after costs.")
        out.append("The agent made money after costs on the total." if tot["above_zero"]
                   else "The agent did not make money after costs on the total.")
        if tot["trades"] < 0.1 * tot["baseline_trades"]:
            out.append(f"WARNING: it took only {tot['trades']} trades against {tot['baseline_trades']}. Skipping loses "
                       "nothing, so this is no sign of skill.")
    out += ["", "LIMITS", "  - A challenger only; the bot does not load it. This is not investment advice.", ""]
    return "\n".join(out)


def report(base: Dict[str, Any], agent: Dict[str, Any], about: List[str], name: str = "PPO") -> str:
    def row(name: str, r: Dict[str, Any]) -> str:
        return (f"  {name:<26}{r['trades']:>7}{r['won']:>7.0%}{r['avg_pct']:>+11.3f}%{r['total']:>+11.2f}%"
                f"{r['dip']:>9.2f}%{r['reward']:>+10.2f}")

    better = agent["total"] > base["total"]
    verdict = [f"The agent {'beat' if better else 'did NOT beat'} the baseline on the total result after costs."
               if agent["trades"] else "The agent took no trades in the test month: no verdict."]   # +0.00% by doing nothing
    if agent["trades"] < 0.1 * base["trades"]:
        verdict.append(f"WARNING: it took only {agent['trades']} trades against {base['trades']}. Skipping loses nothing, "
                       "so this is no sign of skill.")
    if agent["total"] <= 0:
        verdict.append("The agent did not make money after costs.")
    return "\n".join([
        f"LEARNING AGENT ({name}), made {time.strftime('%Y-%m-%d %H:%M')}", *about, "",
        f"TEST MONTH, never seen in training: {base['signals']} breakout signals. Per trade and total are after costs;",
        "total and deepest dip are in percent of the starting balance.",
        f"  {'':<26}{'trades':>7}{'won':>7}{'per trade':>12}{'total':>12}{'dip':>10}{'reward':>10}",
        row("always take, always hold", base), row("the agent", agent),
        f"  The agent closed {agent['agent_closed']} of its {agent['trades']} trades itself.", "",
        *verdict, "",
        "LIMITS",
        "  - One run on one month: a good result can be chance. It is a challenger only; the bot does not load it.",
        "  - Every order fills in full at the candle price (no realistic fill model yet, B33).",
        "  - This is not investment advice.", ""])


def note(out: Path, verdict: Dict[str, Any]) -> None:
    """The run's verdict beside its model (the model register reads it) and in latest.json, one entry per coin and
    kind of agent: PPO under the coin's name, a challenger under coin:algo. A run that trained no model (a failed
    known-answer check) is in latest.json only."""
    if verdict.get("model"):
        atomic_write((out / verdict["model"]).with_suffix(".json"), json.dumps(verdict, indent=1))
    latest = out / "latest.json"
    try:
        coins = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        coins = {}
    algo = verdict.get("algo") or "ppo"
    key = verdict["coin"] if algo == "ppo" else f"{verdict['coin']}:{algo}"
    if len(verdict.get("coins") or ()) > 1:   # a run on several coins replaces this kind's runs on any of them
        coins = {k: v for k, v in coins.items() if not (isinstance(v, dict) and (v.get("algo") or "ppo") == algo
                                                        and (v.get("coin") in verdict["coins"] or v.get("coins")))}
    atomic_write(latest, json.dumps({**coins, key: verdict}, indent=1))


def keep_newest(out: Path, keep: int = KEEP, algo: str = "ppo") -> None:
    """The newest agents of this kind stay; older ones move, with their reports, to afgevallen/rl beside this folder."""
    old = sorted(out.glob(f"{algo}_*.zip"), key=lambda f: (f.stat().st_mtime, f.name), reverse=True)[keep:]
    to = out.parent / "afgevallen" / "rl"
    for model in old:
        to.mkdir(parents=True, exist_ok=True)
        for f in (model, model.with_suffix(".txt"), model.with_suffix(".json")):
            if f.exists():
                f.replace(to / f.name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train the PPO agent in the practice world (read-only).")
    ap.add_argument("--data", default=str(ROOT / "data" / "klines"), help="folder with <SYMBOL>/1m/ zips")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--symbols", default="", help="B112b: comma list of coins to learn and be judged on (instead of --symbol)")
    ap.add_argument("--test-months", type=int, default=1, help="B112b: the newest this many test months, each judged")
    ap.add_argument("--test-month", default="", metavar="YYYY-MM",
                    help="default: the newest month in the files")
    ap.add_argument("--train-months", type=int, default=6, help="months before the test month to learn on")
    ap.add_argument("--rule", default="auto_bodem", help="exit rule (config.EXIT_RULES)")
    ap.add_argument("--leverage", type=int, default=10, help="fixed; it only sets the position size in the practice world")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--max-minutes", type=float, default=MAX_MINUTES, help="stop learning after this long")
    ap.add_argument("--threads", type=int, default=MAX_THREADS, help=f"processor threads, at most {MAX_THREADS}")
    ap.add_argument("--out-dir", default=str(ROOT / "models" / "rl"))
    ap.add_argument("--costs", choices=("fixed", "sim"), default="fixed",
                    help="the fixed costs (default), or those of the saved calibration (tools/fill_sim.py, B33)")
    ap.add_argument("--seed", type=int, default=0, help="default: a new one every run (written in the report)")
    ap.add_argument("--check-steps", type=int, default=CHECK_STEPS, help="the known-answer check's steps; 0 skips it")
    ap.add_argument("--algo", choices=tuple(ALGOS), default="ppo", help="the agent (ppo) or a challenger of it")
    a = ap.parse_args(argv)
    title = ALGOS[a.algo]
    threads = max(1, min(a.threads, MAX_THREADS))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(threads)   # before numpy and torch load
    try:
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e.name} is missing: run this with the agent's own Python (.venv-agent: Setup OKX Desk.bat builds it)")
    if a.algo == "rppo":
        try:
            from sb3_contrib import RecurrentPPO
        except ModuleNotFoundError:   # a challenger only: the round goes on without it
            print("sb3-contrib is not installed here: Recurrent PPO skipped.", flush=True)
            return 0
    from stable_baselines3 import SAC
    torch.set_num_threads(threads)
    seed = a.seed or int.from_bytes(os.urandom(3), "big") % 1_000_000 + 1

    def make_model(world, rollout, verbose=0):
        if a.algo == "sac":   # off-policy: it learns from a store of earlier answers, after a first `rollout` of them
            return SAC("MlpPolicy", make_env(world, EPISODE_STEPS, random_start=True, sized=True), gamma=GAMMA,
                       learning_starts=min(1000, rollout), buffer_size=100_000, seed=seed, device="cpu", verbose=verbose)
        algo, policy = (RecurrentPPO, "MlpLstmPolicy") if a.algo == "rppo" else (PPO, "MlpPolicy")
        return algo(policy, make_env(world, EPISODE_STEPS, random_start=True), n_steps=rollout, batch_size=64,
                    gamma=GAMMA, ent_coef=ENT_COEF, seed=seed, device="cpu", verbose=verbose)

    coins = [s.strip().upper() for s in a.symbols.split(",") if s.strip()] or [a.symbol]
    label = coins[0] if len(coins) == 1 else \
        f"{len(coins)} coins ({', '.join(c[:-4] if c.endswith('USDT') else c for c in coins)})"
    newest = a.test_month or last_month(Path(a.data), coins[0])
    tests = test_months(newest, a.train_months, max(1, a.test_months))
    test = tests[-1]
    said = tests[0] if len(tests) == 1 else f"{tests[0]} to {tests[-1]}"
    checked = "skipped"
    if a.check_steps:
        print(f"Known-answer check: {a.check_steps} steps in two made-up worlds ...", flush=True)
        ok, checked = known_answer(make_model, a.check_steps, a.algo)
        print(f"  {checked}", flush=True)
        if not ok:
            out = Path(a.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            note(out, {"coin": label, "coins": coins, "algo": a.algo, "agent": title,
                       "made": time.strftime("%Y-%m-%d %H:%M"), "test_month": said, "seed": seed, "check": "failed",
                       "check_said": checked})
            print("The agent set-up failed the known-answer check: the agent is not trained, and there is no verdict.",
                  flush=True)
            return 0
    print(f"Reading {', '.join(coins)}: learning on {month_add(tests[0], -a.train_months)} up to {tests[0]}, testing on "
          f"{said} ...", flush=True)
    cal = fs.load(ROOT / "logs" / "training") if a.costs == "sim" else None
    learns, judges = worlds(Path(a.data), coins, tests, a.train_months, a.rule, a.leverage, cal)
    if not learns:
        raise SystemExit(f"none of {', '.join(coins)} could be read from {a.data}")
    print(f"{sum(len(w.signals) for w in learns)} signals to learn on, {sum(len(w.signals) for _c, _m, w in judges)} to "
          f"test on. Training {a.steps} steps, {threads} threads ...", flush=True)
    t0 = time.time()
    rollout = min(2048, max(64, a.steps))
    model = make_model(learns if len(learns) > 1 else learns[0], rollout, verbose=1)
    stop_at = t0 + a.max_minutes * 60

    class Watch(BaseCallback):
        """Stops when the time is up, and keeps the share of TAKE in every SHARE_EVERY steps (each step is a signal;
        an answer above 0 takes)."""
        shares: List[float] = []
        taken = steps = 0

        def _on_step(self) -> bool:
            import numpy as np
            self.taken += int((np.asarray(self.locals.get("actions"), dtype=float).ravel() > 0).sum())
            self.steps += 1
            if self.steps == SHARE_EVERY:
                self.shares.append(self.taken / self.steps)
                self.taken = self.steps = 0
            return time.time() < stop_at

    watch = Watch()
    model.learn(total_timesteps=a.steps, callback=watch)
    minutes = (time.time() - t0) / 60
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{a.algo}_{coins[0] if len(coins) == 1 else 'multi'}_{time.strftime('%Y%m%d-%H%M%S')}"
    with atomic_output(f"{stem}.zip") as draft, draft.open("wb") as file:
        model.save(file)
    print("Testing ...", flush=True)
    rows = [{"coin": c, "month": m, "base": evaluate(w, baseline), "agent": evaluate(w, decider(model, a.algo))}
            for c, m, w in judges]   # every coin in every test month
    tot = total(rows)
    agent = {"avg_size": None}
    sizes = [r["agent"]["avg_size"] for r in rows if r["agent"]["avg_size"] is not None]
    if sizes:
        agent["avg_size"] = sum(sizes) / len(sizes)
    chance = sorted(x for _c, _m, w in judges for x in take_chances(model, w)) if a.algo == "ppo" else []
    median, highest = (chance[len(chance) // 2], chance[-1]) if chance else (None, None)
    answers = sorted(float(np.asarray(model.predict(squash(w.reset(k)), deterministic=True)[0]).ravel()[0])
                     for _c, _m, w in judges for k in range(len(w.signals))) if a.algo == "sac" else []
    weights = [w for w in (pw.W_DIP, pw.W_TRADE, pw.W_EXPOSURE) if w]
    about = [f"Coin {label}, exit rule {a.rule}, {a.leverage}x, position {judges[0][2].position_pct:.1%} of the balance, "
             + ("simulated costs per trade (B33) plus funding." if cal else f"costs {pw.COST_BPS:g} bps per trade plus funding."),
             f"Learned on {month_add(tests[0], -a.train_months)} up to (not including) {tests[0]}: "
             f"{sum(len(w.signals) for w in learns)} signals, {model.num_timesteps} steps in {minutes:.0f} minutes on "
             f"{threads} threads. Test month{'s' * (len(tests) > 1)}: {said}.",
             f"One decision per signal: a trade taken is held until the exit rule ends it. Seed {seed}, exploration "
             + ("bonus (ent_coef) set by SAC itself; it takes a trade with the share of the position its answer gives."
                if a.algo == "sac" else f"bonus (ent_coef) {ENT_COEF}."),
             "Reward: each trade's result after the real costs and funding only." if not weights else
             f"Reward: each trade's result after costs, with penalties (dip {pw.W_DIP}, trade {pw.W_TRADE}, "
             f"exposure {pw.W_EXPOSURE}).",
             f"Known-answer check: {checked}.",
             f"Share of TAKE per {SHARE_EVERY} steps of training: " + " ".join(f"{s:.2f}" for s in watch.shares) + ".",
             f"Chance of TAKE at the test month's {len(chance)} signals: median {median:.3f}, highest {highest:.3f}."
             if chance else
             f"Answer at the test month's {len(answers)} signals (above 0 takes, with that share of the position): "
             f"median {answers[len(answers) // 2]:+.2f}, highest {answers[-1]:+.2f}; its trades averaged "
             + (f"{agent['avg_size']:.0%} of the position." if agent["avg_size"] is not None else "nothing, it took none.")
             if answers else f"Chance of TAKE: not shown for {title}, whose answer depends on the signals before."]
    text = report(rows[0]["base"], rows[0]["agent"], about, title) if len(rows) == 1 else report_many(rows, about, title)
    atomic_write(Path(f"{stem}.txt"), text)
    note(out, {"coin": label, "coins": coins, "algo": a.algo, "agent": title, "costs": a.costs,
               "made": time.strftime("%Y-%m-%d %H:%M"), "test_month": said, **tot,   # the verdicts on the total
               "by_coin_month": [{"coin": r["coin"], "month": r["month"], "agent_pct": round(r["agent"]["total"], 3),
                                  "baseline_pct": round(r["base"]["total"], 3), "trades": r["agent"]["trades"],
                                  "baseline_trades": r["base"]["trades"]} for r in rows],
               "timesteps": int(model.num_timesteps), "minutes": round(minutes, 1), "model": f"{stem.name}.zip",
               "seed": seed, "check": "passed" if a.check_steps else "skipped",
               "take_median": None if median is None else round(median, 4),
               "take_max": None if highest is None else round(highest, 4),
               "take_per_rollout": [round(s, 3) for s in watch.shares],
               **({"answer_median": round(answers[len(answers) // 2], 4), "answer_max": round(answers[-1], 4),
                   "avg_size": None if agent["avg_size"] is None else round(agent["avg_size"], 4)} if answers else {})})
    keep_newest(out, algo=a.algo)
    print(f"\n{text}\nModel and report: {stem}.zip / .txt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
