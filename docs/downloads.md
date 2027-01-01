# Verify, update and download market data

## Historical catalogue

1. On the dashboard PC, open **Home → Market Data Engine → Details → Data sources**. Scroll to the historical catalogue and expand a source. Expand a data type to see date coverage and gaps. **Open folder** opens its local storage in Explorer.
2. Choose the action available for that source.

   | Button | What it does |
   | --- | --- |
   | **Verify** | Reads catalogued files and checks whether they exist, open, match their checksum and have valid time rows. |
   | **Update** | Asks for newer data from supported sources. For Binance, it checks new months of coins already present. |
   | **Download** | Fetches missing history where supported, including Binance archives and CryptoDataDownload files. |

3. Read the job's progress and **What went wrong** if shown. Only one job runs at a time, at low priority. A job stops when training opens. A fresh copy may show no catalogue rows, so there is no source button to press yet. Use **Public data** on [First setup](install.md#3-first-start) to start the first public history download. For a smaller manual check, use the [local candle downloader](history.md#start-with-public-candles).

Some sources only support **Update**, and some need a manual download. The panel explains disabled buttons. A wide Binance download can take hours and many GB. There is no fixed time or size estimate for all sources. Check the drive for the data destination before downloading. For example, `Get-PSDrive -PSProvider FileSystem` shows free space in PowerShell. Keep room for temporary files as well as saved files. The separate `tools/download_binance.py` command accepts `--keep-free-gb` and defaults to 5 GB of free space. The catalogue buttons do not expose that flag.

The archive store normally lives in `Market-Data` beside the repository. Set `OKX_MARKET_DATA` to a local folder you control before starting the dashboard if you use a separate store. The engine's `data/` inbox and candle folders have a separate layout. [Historical data](history.md)

## Scheduled downloads

**Training → Now → Market downloads** shows gold and US M2 coverage and its last check. On the dashboard PC, press **Update now** for a manual refresh. **Settings → Market downloads** controls the daily gold/M2 check, which defaults on. **Automatic CMOM downloads** on Training controls weekly-momentum inputs and defaults off. Watch the card for updated coverage or a refresh error.

Code. [Data source actions](../dashboard/data_sources.py), [archive jobs](../dashboard/data_jobs.py), [store layout](../engine/market/market_store.py), [coin archive readers](../engine/market/market_coins.py), [scheduled downloads](../dashboard/market_downloads.py), [gold and M2 readers](../engine/market/dashboard_feeds.py).

## Screenshots

### Old data

| Wide | Phone |
| --- | --- |
| <a href="screenshots/market-old-data-1440.png"><img src="screenshots/market-old-data-1440.png" width="560" alt="Old data at 1440 pixels"></a> | <a href="screenshots/market-old-data-390.png"><img src="screenshots/market-old-data-390.png" width="156" alt="Old data at 390 pixels"></a> |
