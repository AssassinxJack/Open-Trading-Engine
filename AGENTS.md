# Working on Open Trading Engine

This Windows project replays market history, trains strategy models and runs a local dashboard with paper trading and separately controlled Live trading.

- `engine/strategies/` holds entry rules. `engine/learning/` holds the catalog, model, input assembly and exam. `engine/market/` holds data readers and collectors.
- `engine/demo/` holds paper accounts. `engine/risk/` and `engine/execution/` hold money-sensitive code. `dashboard/` holds pages and HTTP handlers.
- `tools/`, `scripts/` and `workers/` hold commands, launchers and remote training. `tests/` holds offline checks.
- `engine/demo/fill_sim.py` defines starter and measured costs. `installer/` holds the Windows setup files and `.github/workflows/setup.yml` builds the release installer.
- Follow [manual setup](docs/install.md#manual-setup) with 64-bit Python 3.13 and the local `.venv`. Start with `dashboard_server.py --env demo --no-control` using that Python. Use an unused loopback port and empty local data for verification.
- Run the closest test with `.\.venv\Scripts\python.exe -m pytest -q path\to\test.py` from the repository. Use synthetic data. See [Contributing](CONTRIBUTING.md).
- Read the matching [guide](README.md#documentation) and the existing call path before changing code. Test behavior changes in Demo before considering Live.
- Touch stops, limits, leverage, sizes, order code or keys only on the user's explicit instruction. Never read or share real credentials, PINs, account records or private logs. Leave Live controls to the user.
