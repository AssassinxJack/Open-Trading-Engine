# Dashboard controls by page

The top menu opens the five dashboard pages. Market Data is a panel on Home. Most action buttons require a dashboard started with controls. An empty setup shows status and missing inputs, and controls tied to an account, round or worker appear when there is one.

| Page | Area and controls | What happens |
| --- | --- | --- |
| Home | **Engine map**, **Demo / Live**, **Start and Stop**, **More** on a phone | Switch the map's view, open Trading, or expand the phone summary. Selecting a view does not start a process. Select a map card, arrow or linked component to inspect its data path. |
| Home | Card drawer, **Details**, **Settings**, **Jump to latest**, **Close** | View component status, linked pages and recorded activity. Jump to the newest entry. Save or reset supported settings and use the drawer to go back to the map. |
| Home | **Actions and status**, **Data and health status**, **Training notice**, **Engine flow and system status** | Expand the health details and any warning. **Done** marks a hardware notice when offered. **Not now** dismisses a suggestion. **Fill the Live start form** fills fields for review. |
| Home | **Market Data Engine**, **Liquidations**, **Market Regime Engine** | Inspect source freshness and coverage, control the public liquidation collector and adjust display thresholds for regime labels. See [market inputs](live-inputs.md). |
| Market Data | **Details → Data sources**, source rows, **Test**, **Save**, **Clear**, **Put back the old one** | Inspect received values, test and save a supported source link or key, clear a key or restore a previous pair from the dashboard PC. |
| Market Data | Historic source rows, **Verify**, **Update**, **Download**, **Open folder**, series and year lists | Inspect coverage and gaps and run a supported [archive job](downloads.md). |
| Market Data | **Settings**, stale-data cutoffs, folder check intervals, **Open inbox folder**, **Load new files** | Adjust display timing and validate [local files](history.md). Manage [OKX keys](okx.md) and the xAI setting on the dashboard PC. |
| Trading | **Demo**, **Live**, **Start Demo**, **Start Live**, **Stop**, **More** | Control the chosen process locally. More also offers pause/resume controls for training and workers when available. Start Live has a separate typed confirmation. |
| Trading | Start form, **Exact Demo variant**, account/model selection, strategy checkboxes, leverage and exit choices where offered, **Save for next Start** | Inspect available starting modes and their checks. Saving a selection and starting Live are separate actions. |
| Trading | **Strategy accounts**, column headers, **All columns**, **Clear filters and order**, account rows | Filter or sort by a column, show extra columns and open an account. Follow the controls for eligible model choices and archived entries where offered. |
| Trading | Account details, **Put on Live**, **Delete this account**, **Hide** | Review decisions, positions and strategy details. Put on Live saves a confirmed choice. Deletion or hiding is separate and subject to the account or row's checks. |
| Trading | **Open positions**, **Position & protection**, **Closed trades**, **Recent decisions**, watchlist, **Show all** | Select a position or open a trade for its recorded checks. Expand tables or select a scanner row to inspect details. Overview and Equity show the selected view. |
| Strategies | **Library**, **Training**, **Demo**, **Duplicate**, edit, archive, restore, approve and export | Inspect an entry or change its local choices. A confirmation explains the scope of a Demo switch. [Strategy guide](strategies.md) |
| Strategies | **Add a strategy**, **Import/Export**, format and metadata fields, **Save in the Library**, **Build this** | Import a compatible Compass JSON file or store Pine/Python text for a builder. |
| Strategies | **Optimization** strategy picker, filters, alternate values, **Save**, resets | Choose what the next round tests. |
| Strategies | **Performance**, **Model Selection**, next-round switches, **Share what worked** | Inspect local records and model choices, set or reset HMM or Claude for the next round, and open the optional share form. |
| Training | **Now**, **Checkpoint**, **Refresh report**, **Force training**, **Pause training / Resume**, **More**, **Show the running step** | Read the current round, ask for a new one, pause or resume work, or jump to its current step. More can show worker controls and the previous attempt. |
| Training | **Now → Market downloads**, **Update now**, **Automatic CMOM downloads** | Refresh gold and US M2 or change the scheduled weekly-momentum input download. |
| Training | **Live view**, round/strategy/coin filters, **Practice + Exam / Exam only**, chart, sort buttons, **How this is counted** | Browse replay activity. Select a month or row, or use the arrow keys on the chart. |
| Training | **Lab**, **Settings · Strategy Engine**, **Claude**, HMM and Claude switches and resets, **What the champion reads** | Access the strategy editor and share form. Inspect inputs, and set next-round HMM and Claude choices. |
| Training | **Computers**, worker controls and records, **Training device**, **Data and health status** | Check this PC. Training runs on this PC. [Help from other PCs](workers.md) is not part of this version. The training code ignores the saved CPU/GPU and takeover choices. |
| Training | **Computers → Disk clean-up** | This build reports that desk-specific clean-up is unavailable. |
| Training | **Evidence**, **Saved models for Live**, **Refresh**, **Go Live**, **Restore previous selection** | Browse saved reports and scheduler/audit details. Go Live saves a confirmed model choice for a later Start Live. Restore chooses the previous selection where available. |
| Training | **History**, round and attempt rows, step details, report links | Inspect saved rounds, their steps and timing. With no saved rounds, the list has nothing to open. |
| Settings | **Search the settings** | Enter a word to filter the settings sections. |
| Settings | **Cards per page**, page picker, **Move up/down**, **Show/Hide**, **Title and settings** | Change the order of movable cards, their visibility and titles. Fixed cards stay in place. |
| Settings | Per-card gear, column controls, refresh, cutoffs, row counts, **Save**, **Reset**, **Change log**, **Undo** | Adjust display and timing. View the last 50 changes and undo supported changes. Secret changes cannot be undone here. |
| Settings | **Market Data Engine**, **Market downloads**, **Experience Database** | Set protected links and credentials locally, set automatic downloads, and view or change the allowed history refresh settings. |
| Settings | **Strategy Engine**, **AI Decision Engine**, **LightGBM Champion**, **Forecast Engine**, **Drift Watch**, **Learning Loop**, **Independent Risk Engine**, **Smart Execution Engine** | Open strategy controls or inspect locked training, analyst, scoring, stop, leverage and sizing values. The paper lab uses up to 10 positions per account, and the exam uses the same ceiling. Some paper accounts have a lower limit. Live's configured position limit defaults to 3, and a saved Compass model can lower it further. The older OKX Demo bot uses the same configured setting. The paper lab, exam and Live allow up to 6 positions in one direction within their total limits. |
| Settings | **Changes from other devices**, **Save PIN**, **Remove PIN** | Manage whether a phone can change supported settings. See below. |
| Settings | **Portable settings**, **Download settings**, **Check file**, **Apply these settings**, **Share what worked** | Move supported preferences to another local copy or review an optional GitHub share. See below. |

## Using a phone

On the dashboard PC, open **Settings**, then **Changes from other devices**. Enter a PIN of at least six digits twice and press **Save PIN**. Turn on phone access in **First setup**, or start the dashboard with `--phone`. On your home network or VPN, open the private address the console prints. Other devices see only the PIN page until you enter the PIN. For 15 minutes the device can view the pages, including Live status and its open and closed positions. It cannot start, stop or change Live or see a key. **Remove PIN** turns off access from other devices.

## Moving or sharing settings

Use **Settings → Portable settings → Download settings** on the dashboard PC. In the other installation choose the JSON, press **Check file**, review the changes and press **Apply these settings**. If the preview becomes stale, check the file again. Enabling Claude from a file requires separate consent. The portable file covers display options, built-in strategy filters and training choices. Credentials, local scripts and private account settings stay local.

**Share what worked** opens a preview of the fields for a GitHub issue. Review the fields and leave out anything private. Open the form only if you choose to share, then review and submit it yourself. A long preview offers **Copy fields** and a blank GitHub form.

Code. [Home and Trading](../dashboard/index.html), [Training](../dashboard/training.html), [Settings](../dashboard/gear.html), [settings controls](../dashboard/gear.js), [settings rules](../dashboard/gear_store.py), [PIN](../dashboard/gear_pin.py), [portable settings](../dashboard/settings_transfer.py), [share form](../dashboard/settings_share.js), [HTTP routes](../dashboard/server.py).

## Screenshots

The [Home phone view](screenshots/home-390.png) shows the bottom menu. The PIN pictures show where you set a PIN on the dashboard PC.

### Home training PCs

| Wide | Phone |
| --- | --- |
| <a href="screenshots/home-training-pcs-1440.png"><img src="screenshots/home-training-pcs-1440.png" width="560" alt="Home training PCs at 1440 pixels"></a> | <a href="screenshots/home-training-pcs-390.png"><img src="screenshots/home-training-pcs-390.png" width="156" alt="Home training PCs at 390 pixels"></a> |

### Portable settings

| Wide | Phone |
| --- | --- |
| <a href="screenshots/dashboard-settings-portable-1440.png"><img src="screenshots/dashboard-settings-portable-1440.png" width="560" alt="Portable settings at 1440 pixels"></a> | <a href="screenshots/dashboard-settings-portable-390.png"><img src="screenshots/dashboard-settings-portable-390.png" width="156" alt="Portable settings at 390 pixels"></a> |

### PIN setup on this PC

| Wide | Phone |
| --- | --- |
| <a href="screenshots/pin-setup-1440.png"><img src="screenshots/pin-setup-1440.png" width="560" alt="PIN setup on this PC at 1440 pixels"></a> | <a href="screenshots/pin-setup-390.png"><img src="screenshots/pin-setup-390.png" width="156" alt="PIN setup on this PC at 390 pixels"></a> |

### Training device

| Wide | Phone |
| --- | --- |
| <a href="screenshots/dashboard-settings-training-device-1440.png"><img src="screenshots/dashboard-settings-training-device-1440.png" width="560" alt="Training device at 1440 pixels"></a> | <a href="screenshots/dashboard-settings-training-device-390.png"><img src="screenshots/dashboard-settings-training-device-390.png" width="156" alt="Training device at 390 pixels"></a> |

### Learning Loop settings

| Wide | Phone |
| --- | --- |
| <a href="screenshots/dashboard-settings-learning-loop-1440.png"><img src="screenshots/dashboard-settings-learning-loop-1440.png" width="560" alt="Learning Loop settings at 1440 pixels"></a> | <a href="screenshots/dashboard-settings-learning-loop-390.png"><img src="screenshots/dashboard-settings-learning-loop-390.png" width="156" alt="Learning Loop settings at 390 pixels"></a> |
