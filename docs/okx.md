# Connect OKX

The current **Demo** button runs the engine's paper lab. It needs public price data and, for a model account, a local model. It needs no OKX account or key. The older `bot.py --demo` and optional history sync use a separate OKX Demo Trading key.

1. For Live only if you intend to use it, sign in to your OKX account, open its API management page and create a key with **Read** and **Trade**. Leave **Withdraw** off. Keep the key, secret and passphrase local. For the older OKX Demo bot, create a separate key in OKX Demo Trading.
2. On the dashboard PC with controls enabled, open **First setup** and go to **Connect OKX**. Enter the key, secret and passphrase together and press **Save** while Live is stopped. The saved row shows status. Use the distinct **OKX Demo · key** row in **Settings → Market Data Engine** only for the older bot or history sync.
3. The same fields can be saved using the local setup menu from the repository folder. Choose **Enter or change Live keys** or **Enter or change Demo keys**. Press Enter to keep a field or type `-` to clear it.

   ```powershell
   .\.venv\Scripts\python.exe configure_keys.py
   ```

4. If you choose to verify a key with OKX, use **Check keys (read-only)** in that menu and choose the matching environment. It reads account configuration and displays permissions. Check the key, secret, passphrase and environment if OKX refuses the request. The Live bot rejects a key with Withdraw permission.
5. Saving a key or a model selection leaves Live off. Only you can use **Start Live** on the dashboard PC. Type LIVE in the confirmation if you choose to start it. Live reads its saved keys at the next start. A phone cannot change credentials or start Live.

The REST links are in the same Settings panel. The public stream link is shown for inspection. Use the read-only dashboard and paper lab for first setup. Never paste credentials into an issue, an AI chat or a shared settings file.

Code. [Local key menu](../configure_keys.py), [dashboard settings](../dashboard/gear_store.py), [start and confirmation checks](../dashboard/server.py), [OKX client](../okx_client.py), [paper lab](../engine/demo/paper_lab.py).

## Screenshots

### Empty OKX key fields in First setup

| Wide | Phone |
| --- | --- |
| <a href="screenshots/okx-fields-1440.png"><img src="screenshots/okx-fields-1440.png" width="560" alt="Empty OKX key fields in First setup at 1440 pixels"></a> | <a href="screenshots/okx-fields-390.png"><img src="screenshots/okx-fields-390.png" width="156" alt="Empty OKX key fields in First setup at 390 pixels"></a> |
