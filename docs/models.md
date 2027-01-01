# Models, inputs and training settings

These controls affect the next round. A paused or resumed round keeps its frozen strategy choices.

1. Open **Training → Lab** and expand **What the champion reads** to inspect the input registry. On a fresh copy there is no saved model report yet.
2. In **Training → Lab → Claude**, or in **Strategies → Model Selection**, keep or change the **HMM** option. It is on by default and trains a second model with two Bitcoin market-regime inputs for comparison. Use **Reset HMM to default** to restore the default.
3. **Claude** is off by default. Turn it on only if you want the next round to send strategy rules and settings, past ideas and outcomes, and per-market backtest summaries to Anthropic via your Claude subscription. Use **Reset Claude to default** to turn it back to the default.
4. See **Strategies → Library** for the Training switches and **Optimization** for entry filters and alternate values. **Model Selection** lists what is planned for the next round. [Strategy settings](strategies.md)
5. **Settings → Learning Loop** shows automatic scheduling and the processor count. These come from `AUTO_TRAIN` and `TRAIN_THREADS` in the configuration code. **Training device** saves the CPU/GPU and worker takeover choices. The training code does not use either choice yet.

There is no general page editor for the model's feature list, fit parameters or weights. When changing the code, keep the same input definitions at training and scoring time. Use only values available at the time of each signal. Check [historical data](history.md) when a report flags unavailable inputs. **Forecast Engine**, **LightGBM Champion** and **Drift Watch** show the configured model and checks. Locked fields are shown for inspection.

**TimesFM** runs locally after weights are available. The optional helper below fetches weights from Hugging Face and, if its older entry model is missing, obtains public OKX candles to fit that model. It does not create a Compass round model. Read the weights licence in the [third-party notices](../THIRD-PARTY.md) first.

```powershell
.\.venv\Scripts\python.exe tools\setup_models.py
```

The helper prints local sizes and checks that both models load. A missing dependency or weights download can stop this step. The keyless dashboard can open without weights.

Code. [Model and feature assembly](../engine/learning/engine_model.py), [prepared history](../engine/learning/compass_inputs.py), [HMM](../engine/market/hmm.py), [round code](../engine/learning/engine_round.py), [settings](../dashboard/gear_store.py), [model setup](../tools/setup_models.py).
