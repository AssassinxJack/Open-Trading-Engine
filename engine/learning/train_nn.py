"""A small neural network on the same trades, inputs and time split as the LightGBM model over all strategies: a
challenger for it, to be held against it with tools/champion_test.py.

    .venv\\Scripts\\python.exe tools\\train_nn.py                  the newest logs\\training\\trades_*.csv.gz
    .venv\\Scripts\\python.exe tools\\train_nn.py --table <file>

Two hidden layers (HIDDEN), trained on the CPU in minutes. Every number is standardised on the learning period and
clipped at CLIP; an unknown one becomes 0 with a flag beside it; the strategy is one input per strategy. Target: the
trade's net result after costs, as for LightGBM (here in percent, so the errors stay small numbers).
The validation trades stop the training (PATIENCE rounds without improvement) and the best round is kept.
Writes models/nn_all_<rule>.pt and .json, and the same plain-language report as the LightGBM trainer. The bot does
not load this file: it exists to be tested. Read-only on the table: no key, no orders, no internet.
shortcut: one fixed network size and learning rate, no search over them; widen that only once a network comes close
to the champion.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from tempfile import TemporaryDirectory
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write, durable_replace  # noqa: E402
import train_all_strategies as ta  # noqa: E402

HIDDEN, CLIP, DROPOUT = (64, 32), 5.0, 0.1
EPOCHS, PATIENCE, BATCH, LEARNING_RATE = 30, 4, 4096, 1e-3
THREADS = 3   # leaves processor cores for the bot and the dashboard


def prepare(X_fit) -> Dict[str, Any]:
    """Mean and spread of every number in the learning period; a column that is never known gets 0 and 1."""
    import numpy as np
    num = np.delete(X_fit, ta.INPUTS.index("strategy"), axis=1)
    with warnings.catch_warnings():   # a column that is unknown everywhere has no mean: that is expected here
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, std = np.nanmean(num, axis=0), np.nanstd(num, axis=0)
    return {"mean": np.where(np.isfinite(mean), mean, 0.0).astype(np.float32),
            "std": np.where(np.isfinite(std) & (std > 0), std, 1.0).astype(np.float32)}


def encode(X, prep: Dict[str, Any]):
    """The network's own form of INPUTS rows: standardised numbers, a flag per unknown one, the strategy one-of-N."""
    import numpy as np
    at = ta.INPUTS.index("strategy")
    num = np.delete(X, at, axis=1)
    unknown = np.isnan(num)
    z = np.clip((np.where(unknown, prep["mean"], num) - prep["mean"]) / prep["std"], -CLIP, CLIP)
    which = np.clip(np.nan_to_num(X[:, at], nan=len(ta.STRATEGIES)).astype(int), 0, len(ta.STRATEGIES))
    strategy = np.eye(len(ta.STRATEGIES) + 1, dtype=np.float32)[which]   # the last place: a strategy it does not know
    return np.concatenate([z, unknown, strategy], axis=1).astype(np.float32)


def network(width: int):
    from torch import nn
    layers, last = [], width
    for size in HIDDEN:
        layers += [nn.Linear(last, size), nn.ReLU(), nn.Dropout(DROPOUT)]
        last = size
    return nn.Sequential(*layers[:-1], nn.Linear(last, 1))   # no dropout right before the answer


def _expect(net, prep: Dict[str, Any], X):
    """Expected net result in bps for INPUTS rows, in chunks so that a million trades fit in memory."""
    import numpy as np
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 65_536):
            out.append(net(torch.from_numpy(encode(X[i:i + 65_536], prep))).squeeze(1).numpy() * 100)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def predict(path: str, X):
    """What a saved network expects of these INPUTS rows (bps after costs); for tools/champion_test.py."""
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=True)   # tensors and plain values only: no code is run
    n = len(saved["features"])
    if not ta.assist.one_model_inputs_match(saved["features"]) or n < len(ta.INPUTS):
        raise ValueError(f"{path}: dit netwerk hoort bij andere invoer dan deze tabel geeft")
    prep = {"mean": saved["mean"].numpy(), "std": saved["std"].numpy()}
    net = network(2 * (n - 1) + len(ta.STRATEGIES) + 1)
    net.load_state_dict(saved["state"])
    return _expect(net, prep, X)


def train(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """(what to save, meta, report)."""
    import torch
    torch.manual_seed(7)
    torch.set_num_threads(THREADS)
    X, y, ts, _strat = ta.arrays(data)
    fit, val, test, _cut = ta.split(ts)
    prep = prepare(X[fit])
    xf, yf = torch.from_numpy(encode(X[fit], prep)), torch.from_numpy(y[fit] / 100).unsqueeze(1)
    xv, yv = torch.from_numpy(encode(X[val], prep)), torch.from_numpy(y[val] / 100).unsqueeze(1)
    net = network(xf.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    loss_of = torch.nn.MSELoss()
    best, kept, since, rounds = float("inf"), None, 0, 0
    for rounds in range(1, EPOCHS + 1):
        net.train()
        order = torch.randperm(len(xf))
        for i in range(0, len(xf), BATCH):
            pick = order[i:i + BATCH]
            loss = loss_of(net(xf[pick]), yf[pick])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            miss = loss_of(net(xv), yv).item()
        print(f"  round {rounds}: error on stopped trades {miss:.5f}", flush=True)
        if miss < best - 1e-7:
            best, kept, since = miss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            since += 1
            if since >= PATIENCE:
                break
    net.load_state_dict(kept)
    meta, report = ta.judge(data, "NEURAL NETWORK ACROSS ALL STRATEGIES", _expect(net, prep, X[val]), _expect(net, prep, X[test]))
    meta = {"model": f"neural network {HIDDEN}: expected net result (bps) of a strategy signal after costs and funding",
            "rounds": rounds, "validation_mse_pct2": round(best, 6), **meta}
    saved = {"state": kept, "mean": torch.from_numpy(prep["mean"]), "std": torch.from_numpy(prep["std"]),
             "features": list(ta.INPUTS), "strategies": list(ta.STRATEGIES)}
    return saved, meta, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A small neural network over every strategy's replayed trades (read-only).")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--out", default="", help="write the network here instead of models/nn_all_<rule>.pt")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"), help="where the tables are and the report goes")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    table = ta.newest_table(out_dir, a.table)
    if table is None:
        print(f"No trade table found in {out_dir}. Run \"Test strategies on Binance.bat\" first.", flush=True)
        return 1
    name = table.name.removeprefix("trades_").removesuffix(".csv.gz")
    print(f"Reading {table.name}. This may take a few minutes.", flush=True)
    t = time.time()
    data = ta.read(table)
    print(f"  {len(data['ts'])} trades across {len(data['coins'])} markets loaded in {time.time() - t:.0f}s. Training ...", flush=True)
    try:
        saved, meta, report = train(data)
    except ValueError as e:
        print(f"  Failed: {e}", flush=True)
        return 1
    import torch
    out = Path(a.out) if a.out else ROOT / "models" / f"nn_all_{ta.rule_of(table)}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        draft = Path(stage) / out.name   # PyTorch embeds the basename in its archive
        torch.save(saved, str(draft))
        durable_replace(draft, out)
    atomic_write(out.with_suffix(".json"), json.dumps({**meta, "table": table.name}, indent=1))
    rep = out_dir / f"een_netwerk_{name}_{time.strftime('%Y%m%d-%H%M')}.txt"
    atomic_write(rep, report)
    print("\n" + report.split("\n2. ")[0], flush=True)
    print(f"  Network saved: {out}\n  Rapport in gewone taal: {rep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
