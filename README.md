# Open Trading Engine

A Windows engine for cryptocurrency strategies, replaying market history, training a model and following trades in a local dashboard. Demo is paper trading and needs no exchange key. Live stays off until you start it yourself.

[Download for Windows](https://github.com/AssassinxJack/Open-Trading-Engine/releases/latest). The installer is unsigned. Check its SHA-256 hash before running it.

This is not financial advice. Real trading can lose all your money. The software comes with no warranty.

<a href="docs/screenshots/home-1440.png"><img src="docs/screenshots/home-1440.png" width="920" alt="Full Open Trading Engine Home dashboard on first start"></a>

```text
Market data → strategy signals → sizing and risk checks → Demo
    └─ historical replay → model training → twelve-month exam
```

## Start here

Use 64-bit Windows and a drive with room for market data. Follow the [Windows installer or manual setup](docs/install.md). A first training round can finish using public history and assumed costs. The engine starts with an empty history and no models.

| Guide | What you can do |
| --- | --- |
| [Install, start, update and remove](docs/install.md) | Check and run the Windows installer, or set up Python by hand. |
| [Strategies](docs/strategies.md) | Copy, import, edit and export strategies. |
| [Models and training settings](docs/models.md) | Inspect model inputs and choose what the next round tests. |
| [Historical data](docs/history.md) | Fetch starter data or validate your own files. |
| [Live market inputs](docs/live-inputs.md) | Find each feed and test and save a supported source link. |
| [Downloads](docs/downloads.md) | Verify, update or download data and check disk space. |
| [OKX connection](docs/okx.md) | Set up credentials locally if you choose to use Live or the older OKX Demo bot. |
| [Demo, training and the exam](docs/training.md) | Follow a round and find its paper account. |
| [Workers](docs/workers.md) | Training runs on this PC. Help from other PCs is not part of this version. |
| [Dashboard controls](docs/dashboard.md) | Find buttons, settings, phone access and optional sharing by page. |

This build defers naming a champion. Every finished training still gets its own Demo account. The engine's design used knowledge of December 2025 through November 2026. An exam on those months is no proof.

## Free to use, and please share back

Open Trading Engine is free and open source under [AGPL-3.0](LICENSE). If you share a changed version, make its source available under the same license. If you offer a changed version over a network, offer its source under the same license to the people who use it.

If you choose to share, press **Share what worked** in Settings or open the [settings issue form](https://github.com/AssassinxJack/Open-Trading-Engine/issues/new?template=share-settings.yml). Share which settings worked and which did not so other users and the maintainer can learn. Leave out keys, balances and order numbers.

Report bugs with the [bug issue form](https://github.com/AssassinxJack/Open-Trading-Engine/issues/new?template=bug.yml). See the [contribution guide](CONTRIBUTING.md) to send a change.

## Edit it with any AI

Open the repository folder in an AI coding tool and ask it to read [AGENTS.md](AGENTS.md). For a chat that cannot open folders, provide that file, the relevant guide above, the source files named in it and one related test. For a bug, add the steps and a short error with private details removed. Never paste API keys, your local settings file, PINs, account details or private logs into an AI. Try changes in Demo first.

| Task | Prompt to copy |
| --- | --- |
| Install | “Read AGENTS.md and docs/install.md. Set up this Windows PC and open the read-only dashboard. Leave Live off and ask before any public data download.” |
| Understand | “Read this file and the matching guide. Explain what calls it, what it reads and writes, and where errors go.” |
| Add a strategy | “Read docs/strategies.md. Add my rule using the existing strategy catalog and dispatch, with a small synthetic-bar test.” |
| Change a setting | “Read the setting's guide. Find where it is saved and used, and whether it applies now, after a restart or at the next round. Change only the setting I name.” |
| Add a source | “Read docs/live-inputs.md and docs/history.md. Add this public source using the existing reader and storage format. Track when each value became available and use a local test fixture.” |
| Fix a bug | “Trace these steps and this error. Make the smallest fix and run the test closest to it.” |
| Send a change | “Read CONTRIBUTING.md. Check the diff for private files, run the focused tests and open a GitHub pull request from my branch.” |

## Screenshots

A fresh local setup at 1440 and 390 pixels.

Select a picture to see the full page.

### Home

Follow the engine map and see which parts are ready.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/home-1440.png"><img src="docs/screenshots/top/home-1440.png" width="560" alt="Home at 1440 pixels"></a> | <a href="docs/screenshots/home-390.png"><img src="docs/screenshots/top/home-390.png" width="156" alt="Home at 390 pixels"></a> |

### Market Data

Open the Market Data panel on Home to check feeds and available history.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/market-data-1440.png"><img src="docs/screenshots/top/market-data-1440.png" width="560" alt="Market Data at 1440 pixels"></a> | <a href="docs/screenshots/market-data-390.png"><img src="docs/screenshots/top/market-data-390.png" width="156" alt="Market Data at 390 pixels"></a> |

### Trading

Demo starts with play money.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/trading-1440.png"><img src="docs/screenshots/top/trading-1440.png" width="560" alt="Trading at 1440 pixels"></a> | <a href="docs/screenshots/trading-390.png"><img src="docs/screenshots/top/trading-390.png" width="156" alt="Trading at 390 pixels"></a> |

### Strategies

Browse the strategy library and open the import tools.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/strategies-1440.png"><img src="docs/screenshots/top/strategies-1440.png" width="560" alt="Strategies at 1440 pixels"></a> | <a href="docs/screenshots/strategies-390.png"><img src="docs/screenshots/top/strategies-390.png" width="156" alt="Strategies at 390 pixels"></a> |

### Training

Follow a round, check required data and open the training tabs.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/training-1440.png"><img src="docs/screenshots/top/training-1440.png" width="560" alt="Training at 1440 pixels"></a> | <a href="docs/screenshots/training-390.png"><img src="docs/screenshots/top/training-390.png" width="156" alt="Training at 390 pixels"></a> |

### Settings

Find display preferences, portable settings and phone setup.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/dashboard-settings-1440.png"><img src="docs/screenshots/top/dashboard-settings-1440.png" width="560" alt="Settings at 1440 pixels"></a> | <a href="docs/screenshots/dashboard-settings-390.png"><img src="docs/screenshots/top/dashboard-settings-390.png" width="156" alt="Settings at 390 pixels"></a> |

### First setup

Set up public data, Demo, an OKX key for Live and optional phone access.

| Wide | Phone |
| --- | --- |
| <a href="docs/screenshots/first-setup-1440.png"><img src="docs/screenshots/top/first-setup-1440.png" width="560" alt="First setup at 1440 pixels"></a> | <a href="docs/screenshots/first-setup-390.png"><img src="docs/screenshots/top/first-setup-390.png" width="156" alt="First setup at 390 pixels"></a> |

### Phone PIN

With phone access on, another device sees only the PIN page. Enter the PIN to view the dashboard for 15 minutes, including Live status and positions. Only this PC can start, stop or change Live or see a key.

<a href="docs/screenshots/phone-unlock-390.png"><img src="docs/screenshots/phone-unlock-390.png" width="156" alt="Phone PIN page at 390 pixels"></a>

See the guides for [Home and Settings panels](docs/dashboard.md#screenshots), [old data](docs/downloads.md#screenshots), [strategy import](docs/strategies.md#screenshots), [training tabs](docs/training.md#screenshots) and the [empty OKX key form](docs/okx.md#screenshots).

## Project files

| Folder | Contents |
| --- | --- |
| `engine/` | Strategies, market inputs, risk, paper trading, training and Rust replay |
| `dashboard/` | Dashboard pages, controls and HTTP server |
| `tools/`, `workers/`, `scripts/`, `installer/` | Local commands, worker code, Windows launchers and installer |
| `tests/` | Offline tests and synthetic fixtures |

See [Contributing](CONTRIBUTING.md) to test and send a change, [Security](SECURITY.md) for private vulnerability reports, and [LICENSE](LICENSE) and [third-party notices](THIRD-PARTY.md) for licensing.
