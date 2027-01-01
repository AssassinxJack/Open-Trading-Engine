# Live market inputs

Open **Home → Market Data Engine → Details → Data sources**. Expand a source under the live list. A row shows its last recorded update or **No record** and recent input values where available. Fresh installs start with empty records. This panel reads local evidence. **Test** makes a small request to the selected source.

1. On the dashboard PC, expand the source and find its **Settings**. Use the existing public link unless you have a compatible HTTPS replacement.
2. **Coinalyze** needs a key. Sign in to your Coinalyze account and get an API key from its API settings. Paste it in the source's **API key** field. Keep it out of the URL. A changed link needs its key again.
3. Press **Test**. When the expected reply arrives, **Save** becomes available for ten minutes. Press **Save** while the link and key still match the tested values. A saved key is masked.
4. Use **Put back the old one** when available to restore a previous pair. **Clear** removes a saved Coinalyze key. A failed test can mean the source is unreachable, the key was rejected or the reply format differs. A stale record can also mean the collector has not run yet.

| Source in the panel | What it reads | Key and link |
| --- | --- | --- |
| OKX | Public prices and scanner observations | Public prices need no key. Fixed in this panel. See [OKX connection](okx.md) for private account credentials. |
| Binance futures | Funding, open interest, positioning and trades | Public. Edit the Binance link. |
| Order book (Binance) | Buy and sell depth near the price | Public. Shares the Binance futures link. |
| Forced closes (Binance and OKX) | Public liquidation streams | Public. Stream links are fixed. Home has the collector controls. |
| Yahoo | Hourly gold, silver, S&P 500 and Nasdaq | Public. Editable link. |
| Dukascopy | Minute gold for training | Public. Fixed link. Update from Training. |
| Farside | Daily BTC and ETH fund flows | Public. Editable link. |
| Cboe | VIX and S&P 500 closes | Public. Editable link. |
| FRED | US market, dollar and rate series | Uses public CSV endpoints. Editable link. |
| US Treasury | Daily yield curve | Public. Editable link. |
| New York Fed | Daily Fed funds observations | Public. Editable link. |
| Federal Reserve | Broad dollar index, US M2 releases and Fed meetings | Public. Fixed official link. |
| ECB | Euro-area M2 | Public. Editable link. |
| Bank of Japan | Japan M2 | Public. Editable link. |
| World Bank | Monthly commodity prices | Public. Editable link. |
| alternative.me | Daily Fear & Greed | Public. Editable link. |
| Coinbase | Hourly BTC-USD | Public. Editable link. |
| Deribit | Options and expected movement | Public. Editable link. |
| Bitfinex | BTC and ETH margin positioning | Public. Editable link. |
| Bybit | Daily long-account share | Public. Editable link. |
| Coinalyze | Open interest and forced closes | Account API key. Editable link and key. |
| Coin Metrics | On-chain network figures | Public community API. Editable link. |
| CoinMarketCap | Total market value and Bitcoin share | Uses a public endpoint. Editable link. |
| CoinPaprika | Bitcoin share | Public. Editable link. |
| DefiLlama | USDT and USDC supply | Public. Editable link. |
| Forex Factory | Economic calendar | Public. Editable link. |
| Whale Alert | Large transfers from its public channel | Public. Editable link. |
| GDELT | Article counts and tone | Public. Editable link. |

**Settings → Market Data Engine** also has the optional xAI sentiment key field. Obtain a key in the xAI API console. Enter and save it locally with the protected controls. To opt in, set `sentiment.enabled` to `true` in your local `settings.json`. This feature sends an instrument ID and a BTC sentiment prompt to xAI and bills your API account. The Data sources **Test** button does not test the xAI key.

Code. [Source registry and test](../dashboard/data_sources.py), [source panel](../dashboard/data_sources.js), [link and credential storage](../engine/market/source_links.py), [Coinalyze reader](../engine/market/coinalyze.py), [collectors](../engine/market/feature_live.py), [protected settings](../dashboard/gear_store.py).
