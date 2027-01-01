# Install, update and remove

You need 64-bit Windows 10 (1809) or 11 on an Intel or AMD processor, and an internet connection. No administrator.

| For | Space |
| --- | --- |
| The program | about 1.5 GB |
| Public market history, only if you start that download | about 55 GB, and the engine always leaves 60 GB free: choose a disk with 115 GB or more free |

## 1. Download and check the file

Take `Open-Trading-Engine-Setup.exe` from [Releases](https://github.com/AssassinxJack/Open-Trading-Engine/releases). GitHub builds it from the tagged source with [this workflow](../.github/workflows/setup.yml).

The file has no paid signature, so Windows does not know it. Your browser may say that it is not commonly downloaded, and Windows may show **Windows protected your PC** with an unknown publisher. Leave Defender and SmartScreen on, and check the file first. In PowerShell:

```powershell
Get-FileHash "$HOME\Downloads\Open-Trading-Engine-Setup.exe"
```

Compare the result with `Open-Trading-Engine-Setup.exe.sha256` on the release page. The same number stands in the log of the build, under **Actions**.

- Every character is the same: you have the file that GitHub built. In the Windows message choose **More info**, then **Run anyway**.
- Something differs: delete the file and do not run it.

## 2. Install

Choose a new or empty folder on this PC. Setup refuses a folder containing any files, an existing installation, or a folder behind a link. The setup then downloads about 310 MB over HTTPS and compares each download with its SHA-256:

- Python from python.org
- the packages of [requirements.txt](../requirements.txt) and Microsoft's C++ runtime files from pypi.org

Everything goes into your folder. Your other Python, PATH, Windows startup, firewall and scheduled tasks stay as they are. The setup adds two shortcuts, **Start** and **Uninstall**, and Windows lists the program under Installed apps.

If setup fails halfway, delete only the new folder that failed to install, then run setup again.

## 3. First start

**Start Open Trading Engine** opens the page in your browser and puts an icon beside the clock. That icon opens, restarts or stops the page.

The page is at http://127.0.0.1:8770. When another program has that port, the engine takes the next free one and opens the right address. Only this PC can open it.

The first page is **First setup**. Every step is optional:

1. **Public data.** One button downloads the public history for a training. It can take many hours and goes on where it was.
2. **Demo.** Paper trading on OKX's public prices, without a key. It needs a model, which a finished training makes.
3. **Connect OKX.** See below.
4. **Phone or another PC.** Off until you set a PIN and turn it on. Another device sees only the PIN screen until it enters the PIN. With the PIN it can view the pages for 15 minutes, including Live status and positions. It cannot start, stop or change Live or see a key. Use this on your home network. Never open the port to the internet.

The normal page also collects public data in the background, and a training can start by itself once the history is there. Pause that on **Training**.

## 4. Connect OKX

Only needed for real trading. Connecting does not start Live.

1. Make an API key at OKX, in the region of your account: [Europe](https://my.okx.com/account/my-api), [US and Australia](https://app.okx.com/account/my-api) or [other countries](https://www.okx.com/account/my-api).
2. Allow **Read** and **Trade**. Never allow **Withdraw**.
3. Put your own IP address on the key. Without one, OKX lets an unused key expire after 14 days.
4. On **First setup** choose the same region, paste the three parts, press **Save**, then **Test**.

The key is written to `settings.json` in the program's folder, as readable text. Anyone who can use your Windows account can read it, and in a folder outside your user folder perhaps other accounts of this PC too. Never share that file. **Test** reads your account settings once from the official OKX host, and says which key it used. Live has its own start and confirmation.

The engine was made for the futures of OKX Europe. Trading in the other regions was never tried.

## Update or uninstall

Version 1.0.0 is the first release. A future release will include update instructions. The setup accepts only a new or empty folder.

To remove the shortcuts and Windows app entry, use **Uninstall** or Windows **Installed apps**. The engine folder, settings, OKX key and data stay on disk. To delete that folder yourself, stop Live, check at OKX that no position or order is open, then close the engine before deleting the folder shown by the uninstaller.

## Your files

`<your folder>` is the one you chose.

| Where | What |
| --- | --- |
| `<your folder>\Open-Trading-Engine` | the program, with `settings.json`, `data`, `logs`, `models` and `state` |
| `<your folder>\Market-Data` | the market history |
| `<your folder>\backups`, `round-code` | copies that a training makes |

## Setup from a checkout

Clone or unzip the repository and double-click `Setup Open Trading Engine.bat`, then `Start Open Trading Engine.bat`. The first sets up Python in the folder. See the manual removal steps below.

## A training on a new PC

Training runs on this PC. Help from other PCs is not part of this version.

- **The costs are assumed at first.** Your PC has not measured any trading costs yet, so a training and Demo count with assumed ones: OKX's public fees of the lowest level, a wide spread that depends on how much the coin trades, and a fixed amount for a worse price at the entry and at the stop. They are chosen on the dear side, but in a fast market the real costs can still be higher. The result, the Demo account and the question before Live say: *Costs are assumed, not measured on your account.* Your own Live trading replaces them, part by part.
- **Check the fee for your region.** The regular OKX tier in `PUBLIC_FEES_BPS` in `engine/demo/fill_sim.py` is 5 basis points for takers and 2 for makers. If you pay more, raise the corresponding number there before training. This can set aside a previously saved assumed-cost file. Measurements can be rebuilt from the retained logs on refresh.
- **What the estimates miss.** A spread needs 20 books. Each coin and direction needs 10 trades for entry or stop slippage. Until then the assumed slip is 20 basis points. The replay uses today's spreads for older years or estimates them by volume. It caps widening at about 1.55 times the spread. Starter impact assumes a $1,000 order. For assumed costs, a quiet or missing-volume minute uses the preceding 24 hours of known turnover divided by 1,440. If the recent price range is flat, impact uses the day's average minute range. If that is flat too, the half-spread stands in for the range. With no volume known for that day, replay and Demo skip the signal. The training result counts these skips under *no volume known*. Larger orders and sudden moves can cost more than the estimates.
- **Demo uses bids and asks.** Replay estimates its fills. Older filled-limit replays omit extra stop slippage. Missing funding can mean a flat rate in replay and no charge in Demo. Historical BTC and ETH ETF flows can include corrections made later. The training report warns when it used either feed. The warning cannot undo the corrections.
- **Spot history is not part of this version's download.**
- A source can be away on the day of your download. The training goes on without it, and its result names every input it had to do without.
- **Time and memory grow with the coins.** A test with fourteen coins took about 11 minutes and 2.5 GB to download minute and daily candles, funding and premium. The round then took 258 seconds and free memory fell by up to 3 GB on a PC with 12 processor threads in use. The full download covers several hundred coins and more files of each: count on a day or longer, and on hours for a training. The trial omitted open interest and order-book files and used no OKX prices. Full download and training time and memory are unverified.
- A finished training gives its model a Demo account, also when it did not pass the exam. With no strategy on its list a model takes no trades.
- TimesFM is not installed by the setup. `.venv\Scripts\python.exe tools\setup_models.py` downloads it, about 1.3 GB.

## Manual setup

1. Install 64-bit Python 3.13 for Windows with the Python launcher. Get a copy of this repository. Use Git if you want to update the same copy later.
2. Open PowerShell in the folder containing `dashboard_server.py`. Create its own Python environment and install the pinned packages.

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe dashboard_server.py --env demo --no-control
   ```

3. Open `http://127.0.0.1:8770/`. **Home**, **Trading**, **Strategies**, **Training** and **Settings** are in the menu. The [Windows launcher](../scripts/Start%20dashboard.bat) opens the same read-only view after setup.
4. An empty copy shows missing data and model status. Follow [historical data](history.md) to add your own files or use **Public data** on **First setup** for the first download. To enable local controls, close your own read-only dashboard and run the last command without `--no-control`. This starts the public liquidation collector and, with the defaults, allows scheduled downloads and training. See [Demo and training](training.md).

If `py -3.13` fails, check that the 64-bit Python 3.13 launcher is installed. If pip fails, read its first error before continuing. For a busy port, append `--port 8871` and use the new port in the URL. If controls are missing, check how the dashboard was started and whether the browser is on the same PC. The phone view is optional. [Dashboard controls](dashboard.md#using-a-phone)

### Update or remove a manual copy

- To update a Git copy, stop work in that copy using its own controls, then close its dashboard. Back up your local files and check for edits with `git status --short`. Run `git pull --ff-only` on your chosen branch, repeat the pip command, and open the read-only view to check it. If Git refuses the update, keep your edits and use a separate checkout for the new version. For an extracted archive, open the new version in a separate folder.
- To remove a manual copy, stop its own training, Demo and collectors before you close it. Back up any local `settings.json`, data, models, state and logs you want to keep. Delete the repository folder and its `.venv` after confirming the path. Archive tools can put a separate `Market-Data` folder next to the repository or use a shared store. Check its location before deleting any data.


Source files for setup and manual use. [Windows installer](../installer/engine.iss), [Python setup](../installer/python.cmd), [start command](../Start%20Open%20Trading%20Engine.bat), [dashboard launcher](../dashboard_server.py), [dependencies](../requirements.txt), [path layout](../tools/paths.py).
