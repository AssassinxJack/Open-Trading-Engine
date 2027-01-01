# Add historical data and your own files

**Home → Market Data Engine → Settings** shows coverage and the file inbox. **Details → Data sources** shows the separate archive catalogue. The inbox supplies the engine's local readers under `data/`. The catalogue describes files in the [market store](downloads.md).

## Start with public candles

From the repository folder, fetch a small set of closed months for two symbols. This is a first check of the candle folder. A full training round needs more history and other inputs.

```powershell
.\.venv\Scripts\python.exe tools\download_binance.py --symbols BTCUSDT,ETHUSDT --interval 1m --start 2026-01 --end 2026-01 --candles-out data\klines --keep-free-gb 10
```

The downloader prints progress per folder. Look for candle ZIPs under `data\klines\<symbol>\1m`. Increase coverage from January 2020 for full training. The round checks the needed candle, funding and open-interest files for each eligible coin and period. The Training report names missing inputs.

## Load your own files

1. On the dashboard PC, open the Market Data Engine settings and select **Open inbox folder**. Put supported files under `data/incoming/files`.
2. Binance-style ZIP names include `BTCUSDT-1m-2026-01.zip` and `BTCUSDT-fundingRate-2026-01.zip`. Funding is monthly. Metrics and book depth use a day suffix. Put 1-minute monthly premium ZIPs in the `premium-index` subfolder. Each ZIP must contain one CSV with the same base name. For candles, funding, premium and book depth, put the original Binance .CHECKSUM file alongside each ZIP. Use UTC and a period that has ended.
3. For personal CSV exports, use one of the filenames and headers below. Keep rows in time order and use the column names shown.

   | File | Required columns |
   | --- | --- |
   | `whale_hourly_flows.csv` | `hour_utc,coin,to_exchange_usd,to_exchange_posts,from_exchange_usd,from_exchange_posts,net_to_exchange_usd` |
   | `coinmetrics_btc_eth_daily.csv` | `asset,time,AdrActCnt,FlowInExNtv,FlowOutExNtv` |
   | `gdelt_hourly_crypto_econ.csv` | `hour_utc,files_present,crypto_articles,crypto_tone_avg,econ_articles,econ_tone_avg` |

4. Press **Load new files** and read the status. Valid files move to their reader's folder. If a round is open, eligible files may wait under `data/incoming/waiting` for the safe handoff. New inputs are for the next round.

An unknown coin, wrong header, repeated times, oversized file or bad ZIP can be refused. An existing file is kept. Refused or already known files remain in the inbox with a reason. Seed candle coverage for the relevant symbol first if the inbox says the coin is unknown. A CSV with a new schema needs a reader change.

Code. [Inbox validation](../dashboard/data_input.py), [Binance downloader](../engine/market/download_binance.py), [candle reader](../engine/market/binance_candles.py), [other inputs](../engine/market/extra_inputs.py), [round inputs](../engine/learning/compass_inputs.py).
