# Demo, training and the exam

## Demo

1. Set up [local data](history.md) and open the [dashboard with local controls](install.md).
2. Open **Trading** directly or use **Start and Stop** from Home. Choose **Start Demo**. The paper lab uses public prices and simulated fills. No exchange key is needed. A fresh copy has no trained model accounts.
3. Open an account in **Trading** to inspect its positions, decisions and details. Use **Stop** in Demo to stop its own process. **Put on Live** changes the selection for a later Live start and requires your approval.

## Train and follow an exam

1. In **Strategies → Library** choose the eligible rules for Training. Review [model options](models.md) and available history. The automatic scheduler is on by default in a dashboard with controls.
2. In **Training**, check **Checkpoint** and the **Training round** card under **Now**. Open **Computers → Data and health status** for missing inputs. Use **Force training** to request a round when available. **Pause training** and **Resume** control an unfinished round. **Refresh report** requests a fresh view.
3. Training replays history and fits a model. The exam replays a twelve-month period with the configured market costs and position limits. In **Live view**, pick the round, strategy and coin. Use **Exam only** to show the exam period. This view displays replay activity.
4. A finished training gets its own Demo account. The report says **Champion selection is deferred and the model still gets a Demo account**. No model can be named champion in this build. If the paper lab is active, look for the model's account in **Trading → Demo**. An active round or missing input can delay what appears on the page.

`FIRST_RUN` in [engine_exam.py](../engine/learning/engine_exam.py) holds the deferral. Setting it to `None` lets the exam name a champion when its other checks pass. The engine was designed with knowledge of December 2025 through November 2026. An exam on those months is no proof. Read the exam's date and prior-exposure labels.

## First round on a new PC

A first training round can finish using public history and assumed costs. The starter costs cover fees, spread and slippage at entry and at the stop. Actual costs can be higher. Home, the training report, the Demo account and the Live confirmation show when the costs are assumed. Measured local order books and Live fills replace assumptions as enough measurements arrive for each coin and cost component. A training round keeps the costs it started with.

The first download leaves out spot history. If a source is unavailable, check **Learned without these inputs** in the training report. Paired exams require measured costs. A quiet minute uses the preceding day's known turnover as a fallback. With no volume known for that day, training and Demo skip the signal. BTC or ETH ETF flows can contain later corrections. The report warns if either feed was used. [Fee levels, first-run size and timing](install.md#a-training-on-a-new-pc)

Code. [Dashboard controls](../dashboard/training.html), [round scheduler](../engine/learning/auto_train.py), [round and Demo publication](../engine/learning/engine_round.py), [exam](../engine/learning/engine_exam.py), [starter and measured costs](../engine/demo/fill_sim.py), [paper lab](../engine/demo/paper_lab.py).

## Screenshots

Select a picture to see the full page.

### Live view

| Wide | Phone |
| --- | --- |
| <a href="screenshots/training-live-view-1440.png"><img src="screenshots/training-live-view-1440.png" width="560" alt="Live view at 1440 pixels"></a> | <a href="screenshots/training-live-view-390.png"><img src="screenshots/training-live-view-390.png" width="156" alt="Live view at 390 pixels"></a> |

### Lab

| Wide | Phone |
| --- | --- |
| <a href="screenshots/training-lab-1440.png"><img src="screenshots/top/training-lab-1440.png" width="560" alt="Lab at 1440 pixels"></a> | <a href="screenshots/training-lab-390.png"><img src="screenshots/top/training-lab-390.png" width="156" alt="Lab at 390 pixels"></a> |

### Computers

| Wide | Phone |
| --- | --- |
| <a href="screenshots/training-computers-1440.png"><img src="screenshots/training-computers-1440.png" width="560" alt="Computers at 1440 pixels"></a> | <a href="screenshots/training-computers-390.png"><img src="screenshots/training-computers-390.png" width="156" alt="Computers at 390 pixels"></a> |

### Evidence

| Wide | Phone |
| --- | --- |
| <a href="screenshots/training-evidence-1440.png"><img src="screenshots/training-evidence-1440.png" width="560" alt="Evidence at 1440 pixels"></a> | <a href="screenshots/training-evidence-390.png"><img src="screenshots/training-evidence-390.png" width="156" alt="Evidence at 390 pixels"></a> |

### History

| Wide | Phone |
| --- | --- |
| <a href="screenshots/training-history-1440.png"><img src="screenshots/training-history-1440.png" width="560" alt="History at 1440 pixels"></a> | <a href="screenshots/training-history-390.png"><img src="screenshots/training-history-390.png" width="156" alt="History at 390 pixels"></a> |
