<div align="center">

<img src="dashboard/logo.svg" width="96" height="96" alt="Open Trading Engine logo">

# Open Trading Engine

### The open source crypto trading bot that tests an idea before it trades it

Train a machine learning model on years of crypto market history, count the costs of every trade, and follow the result with paper money. All on your own Windows PC.

[![Latest release](https://img.shields.io/github/v/release/AssassinxJack/Open-Trading-Engine?label=release&color=2ea043)](https://github.com/AssassinxJack/Open-Trading-Engine/releases/latest)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-1f6feb)](LICENSE)
![Windows 10 and 11](https://img.shields.io/badge/Windows-10%20%7C%2011-1f6feb)
![Python 3.13](https://img.shields.io/badge/Python-3.13-1f6feb)

**[Download for Windows](https://github.com/AssassinxJack/Open-Trading-Engine/releases/latest)** &nbsp;·&nbsp; [Installation guide](docs/install.md) &nbsp;·&nbsp; [Documentation](#documentation) &nbsp;·&nbsp; [Questions](#questions)

<a href="docs/screenshots/engine-map.png"><img src="docs/screenshots/engine-map.png" width="100%" alt="Open Trading Engine dashboard: market data, strategies and trading costs flow into the LightGBM model, then through safety limits to paper trading and live trading"></a>

<sub>The engine map on the Home page, shown with the built-in sample data.</sub>

</div>

## Why Open Trading Engine

Most trading bots show you a beautiful backtest. Then fees, spread and slippage eat the profit.

Open Trading Engine is built around that problem. It counts trading costs in training, in the exam and in paper trading. It locks the starting model before a twelve-month exam, reports earlier attempts on the same months, and uses statistical checks that make it harder for a lucky result to pass as skill.

## Features

| | |
| --- | --- |
| **54 built-in strategies** | Breakout, trend, momentum, mean reversion, funding rate and more. Switch them on or off, copy them and tune their filters. |
| **Machine learning** | A LightGBM model scores the signals for each coin and can also say no. A second one scans for entries when no strategy fires. |
| **Backtesting with costs** | Fees, spread, slippage and funding are counted per coin. Estimates fill in until your own measurements exist. A Rust replay handles the heavy calculations. |
| **More than price charts** | Funding, open interest, ETF flows, gold, the dollar, interest rates, VIX, news and large Bitcoin transfers, from about twenty free public sources. |
| **Paper trading** | Demo follows real market prices with play money. No exchange account and no API key. |
| **Safety limits** | Position limits sit outside the model, and the model cannot change them. |
| **Live trading on OKX** | Optional and off by default. Only you can start it, from your own PC. |
| **Windows tray icon** | See what is running and control Demo from the icon beside the clock. [More about the tray](#always-within-reach-in-the-windows-tray) |
| **Runs on your own PC** | The core needs no cloud account. Claude as a strategy researcher is optional, off by default and uses your own subscription. View the dashboard on your phone with a PIN. |

<a href="docs/screenshots/strategy-library.png"><img src="docs/screenshots/strategy-library.png" width="100%" alt="Crypto trading strategy library with breakout, trend, EMA cross, squeeze, funding and momentum strategies"></a>

<div align="center"><sub>The strategy library. Every strategy has its own switch for training.</sub></div>

## How it works

1. **Collect.** One button downloads public market history from 2020 onwards.
2. **Test.** The engine replays every chosen strategy on that history, after costs.
3. **Train.** The model learns from the winning trades and the losing ones.
4. **Examine.** The starting model is locked and tested on twelve separate months, next to a version that refits every month with only what was known at the time.
5. **Follow.** Every finished training gets its own paper account, so you can watch it on today's market.

## Quick start

1. [Download the installer](https://github.com/AssassinxJack/Open-Trading-Engine/releases/latest) and [check the file](docs/install.md#1-download-and-check-the-file).
2. Choose an empty folder. Python and everything else is set up for you, without administrator rights.
3. Open the dashboard, press **Get market history** and let the first training run.

You need an Intel or AMD PC with 64-bit Windows 10 (version 1809 or later) or Windows 11, and a disk with at least 115 GB free for the full market history. Prefer to work from the source? Follow the [manual setup](docs/install.md#manual-setup).

## Always within reach in the Windows tray

Start the engine and its icon appears beside the Windows clock. No extra window stays open. Hover over the icon to see whether training is running and, while the dashboard responds, Live, Demo and the liquidation collector.

| The dot | What it means |
| --- | --- |
| Amber | The dashboard does not respond, or Live, Demo or the collector is stopping. |
| Green | Otherwise: Live is running. |
| Grey | Otherwise: Live is off. |

Click the icon with the right mouse button to:

- open the dashboard, First setup or the log
- start, stop or restart Demo and the liquidation collector
- start or restart the dashboard, or stop it when no training runs
- stop Live, with a second click to confirm

The tray can never start Live. It opens the dashboard, where you type LIVE yourself.

## Documentation

| Guide | What you can do |
| --- | --- |
| [Installation](docs/install.md) | Install, start and remove the engine. |
| [Strategies](docs/strategies.md) | Copy, import, edit and export strategies. |
| [Training, exam and Demo](docs/training.md) | Follow a training round and open its paper account. |
| [Models and settings](docs/models.md) | See what the model reads and choose what the next round tests. |
| [Historical data](docs/history.md) and [downloads](docs/downloads.md) | Get market history or use your own files. |
| [Live market inputs](docs/live-inputs.md) | See each data source, test it or replace it. |
| [OKX connection](docs/okx.md) | Connect an exchange account, if you choose to. |
| [Dashboard](docs/dashboard.md) | Find every button, phone access and sharing. |
| [Workers](docs/workers.md) | What runs on this PC and what does not. |

## Change it with AI

You do not have to be a programmer. Open the folder in an AI coding tool, ask it to read [AGENTS.md](AGENTS.md), and copy one of these prompts.

| Goal | Prompt |
| --- | --- |
| Install | “Read AGENTS.md and docs/install.md. Set up this Windows PC and open the read-only dashboard. Leave Live off and ask before any public data download.” |
| Add a strategy | “Read docs/strategies.md. Add my rule using the existing strategy catalog and dispatch, with a small synthetic-bar test.” |
| Add a data source | “Read docs/live-inputs.md and docs/history.md. Add this public source using the existing reader and storage format. Track when each value became available and use a local test fixture.” |
| Fix a bug | “Trace these steps and this error. Make the smallest fix and run the test closest to it.” |

Never paste API keys, PINs, account details or private logs into an AI.

## Questions

**Is it really free?**
Yes. The full source code is here under AGPL-3.0, with no paid version. Two extras depend on other services: Coinalyze data needs its own key, and the Claude researcher needs a Claude subscription.

**Do I need an exchange account?**
No. Market history, training and paper trading work without an account or an API key. An OKX key is needed only for live trading.

**Which coins and markets does it trade?**
Crypto futures on OKX, made for OKX Europe. It learns from public Binance futures history.

**Will it make money?**
Nobody can promise that, and this release comes without a model that has proven a profit. The engine helps you find out whether an idea survives costs before you risk anything.

**Does it work on a Mac or Linux?**
Not at the moment. It is made for 64-bit Windows.

## Contribute

- **Like the project?** Give it a star, so other people can find it.
- **Found settings that work, or that don't?** Use **Share what worked** in Settings or the [settings form](https://github.com/AssassinxJack/Open-Trading-Engine/issues/new?template=share-settings.yml). Leave out keys, balances and order numbers.
- **Found a bug?** Fill in the [bug form](https://github.com/AssassinxJack/Open-Trading-Engine/issues/new?template=bug.yml).
- **Want to change the code?** Read [Contributing](CONTRIBUTING.md). Report a security problem [privately](SECURITY.md).

## Good to know

- **Risk.** This is software, not financial advice. Trading with real money can lose all of it. Start in Demo.
- **Version 1.0.0.** Live trading has not been tried with a real account in this public version. The exam currently reports a result without naming a winning model, so a model on Live is your own choice and not a sign that it passed. The engine was designed with knowledge of December 2025 through November 2026, so an exam on those months is no proof.
- **License.** [AGPL-3.0](LICENSE), without warranty. If you share a changed version, or offer one over a network, share its source under the same license. See also the [third-party notices](THIRD-PARTY.md).
