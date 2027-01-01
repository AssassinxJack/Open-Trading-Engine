# Engine criteria
**Version 2 introduces the A2 shortlist, the A3 basket and a scope limited to the 30 busiest coins.**
Freeze the criteria before the first sweep.

## A. When does a configuration qualify? (development data only, all of it)
Folds: test periods of half a year, 2022-H1 to 2025-H1, and July to November 2025: eight. For every fold a strategy's setting and exit are chosen on trades that were closed before the fold began, by the lower end of the average net result (mean minus z standard errors over weeks, z for the best of all its settings). The fold itself is only looked at with that choice. All folds together are the strategy's unseen result.
Scopes tried: all markets, and each of the six markets of `lessons.MARKETS`; each for all coins and for the 30 busiest (dollars traded in the month before, known at that moment), because small coins cost several times more. Fourteen scopes; a scope is a trial like any other.

### A1. Level "proven"
A line (strategy, exact setting, exit, scope) is proven when ALL are true:
1. **Earns:** average net a trade above 0 over all folds after fees, spread, slippage and funding per coin.
2. **Enough:** at least 200 trades on at least 60 different days and 10 coins. A rule made for Bitcoin or Ether alone: 100 trades on 60 days.
3. **More than luck:** one-sided test on weekly sums (sign flips of whole blocks of four neighbouring weeks, because a trade can run 14 days and two weeks then share it; 10,000 draws; 1,000,000 for a line with 10 or fewer draws above it, because 10,000 can not show a chance as small as the test asks), Benjamini-Hochberg at 5% over every strategy and scope that was tried, also the failed ones. The choice of the setting inside a fold uses only the past, so the settings are already paid for; their number is reported.
4. **Stable:** above 0 in at least 60% of the folds in which its data existed (at least three folds with 20 trades or more), and still above 0 without its best month and without its best coin (the last not for a Bitcoin or Ether rule).
5. **Robust costs:** above 0 with spread and slippage 1.5 times as high.
6. **No lonely peak:** more than half of the settings one step away earn above 0 over the same folds.
7. **Tradable:** stop at most 6%, coin and contract existed and traded at that moment, still above 0 in a replay with at most 10 positions and 6 one way (a full book: the coin with the most dollars traded in 24 hours goes first), and Demo can work the rule out at the whole hour with a live source for every feed it reads. A rule on a feed whose old figures were corrected afterwards (marked "revised later" in the manifest, for example the exchange flows of Coin Metrics) can come on A2, never be proven alone: nobody knows what stood there at the time.
A week belongs to the past of a fold when it ended 15 days before the fold; the last decisions counted are of 15 November 2025; a setting can be chosen from 20 trades in 8 different weeks on; a fold counts for point 4 from 20 trades on; equal risk means that every trade loses the same at its first stop.
The exact setting on the approved list is the one the same choice gives on all development data; it must itself be above 0 over the folds.
Pure-noise check before the real sweep: 20 made-up markets through the whole procedure, a line may pass in at most 1 of 20 (2 of 20: twenty fresh ones, then at most 3 of 40). Planted check: a rule with +40 bps is found in at least 8 of 10, asked of ten rules that trade often enough for 40 bps to be 6 standard errors on the noise markets . Also report: how often such a planted daily rule comes on the list of A2, and how often a basket of ten of them is proven.

### A2. Level "best, not proven"
Always made, also when lines are proven. From all lines that pass 1, 2, 5 and 7 and the first half of 4, the ten with the highest lower end of the average net result over the folds; at most one line per strategy and three per family. They are the best of what was tried and may be luck; every list, page and report says so.
The model learns from and may trade proven lines and "best, not proven" lines alike, each marked with its level. **This version limits "best, not proven" to the exam and Demo.**
A line that did not earn after costs over the folds is never on a list. If not one line in the whole sweep earned, the list is empty and that is said; with this many lines that is not expected.

### A3. The basket
Many small edges together can be proven when none is alone. In every fold: the ten best lines by the rule of A2, chosen on the past of that fold only, traded together with equal risk, 10 positions and 6 one way. The basket is one trial and is judged by A1, points 1 to 5. Proven: its ten lines of today are marked "proven together", may only be traded together, and count as proven.

## B. Rules the model finds itself
The scan model may point at moments without any strategy signal. Such a pattern is written down as a rule in the same block language. As with settings, the finding itself is walked forward (a fixed date would shut out every pattern in ETF data): at the start of every fold the scan model looks only at trades closed before it and writes at most ten rules; those are judged in that fold alone. All folds together are the unseen result of the strategy "the scan", with the same fourteen scopes as trials, judged by A1 and A2. Its exact rules of today are the ones the same search gives on all development data. Until it is on the list (A1, A2 or A3) it can not trade.

## C. The model's thresholds
Fitted walk-forward over the same folds, **and in every fold with the list as it would have been then**: the lines chosen by A2 on the past of that fold only (the same choice as the basket of A3), not today's list. Using the final list would let information from later folds influence the threshold. The entry threshold is the one with the best total net result over the folds that has at least 100 accepted trades and a positive result; none: the model abstains. Chosen before the lock, one threshold for all markets.
**Luck check on the threshold:** it counts as found when at most 5% of 1,000 draws without any edge (the same results moved down to an average of 0 when above it, then whole blocks of four neighbouring weeks drawn with replacement, all coins of a moment together, and searched with the same cuts as the real one) give as much.  Not so: the searched threshold is thrown away and a fixed one takes its place, not searched: the expected net result must be at least as large as the trade's expected costs. With that fixed one the folds must still show 100 accepted trades and a positive result, else the model abstains. The report says which of the two was used; with the fixed one it says "threshold not proven".

## D. The final exam (once, after LOCK.json)
Same moments, coins, costs, start money (1,000 dollars), sizes, 10 positions and 6 one way for: the challenger, the incumbent (the prior model with its own strategy), "take every approved signal", and no trades.
The challenger becomes champion, for Demo only, when ALL are true:
1. net result over the twelve months above 0 after costs;
2. at least 50 closed trades;
3. largest drawdown at most 20% and not more than 1.25 times the incumbent's when the incumbent earned;
4. better than the incumbent with 95% certainty (blocks of four neighbouring weeks drawn 10,000 times, one-sided). No exception, also not for a tie;
5. inputs complete: every feed of the feature manifest seen in training is present in the exam rows or has a named state.
If the incumbent learned from any trade after the border, its result is flattered: then the same recipe, fitted on development data only, stands in as the incumbent for points 3 and 4, and the real one is shown beside it with that remark.
Tie (difference under 1 dollar): the incumbent stays.
Every arm decides first and then the account's limits apply: a signal an arm refused never hides the next one.
Neither earns: "no eligible champion", with the reasons. The incumbent stays where it is; nothing goes to Live.
Always reported: moments judged, accepted, refused, refusals that avoided a loss, refusals that missed a profit, the sums of both, share won, average a day, result per month and per market.

## E. After the exam: learning up to today, and the next rounds
1. When the exam names a champion, the same recipe with the same list is taught once more on everything closed up to today: the exam months and the closed Demo trades, losses included. It is checked first: a stand-in taught up to three months ago and the exam's version trade those last three months; the version of today goes to Demo only when its stand-in made at least as much. Otherwise the exam's version goes.
2. In every later round the border moves along: the exam is always the twelve newest whole months, the learning ends before them, and the folds move with it. Months an earlier exam opened are named as seen.
3. So a Demo loss counts in the very next round (through 1, as rows of the version of today), not a year later. Its proposal for a change waits as point 5 says.
4. The scan learns from the first crypto data on, not from 2020: before a coin's futures existed, moments on its dollar spot price (Bitcoin from 2014), long side only, with the desk's costs for a coin of that size and no funding. Those moments teach patterns; a rule from them still has to qualify on the folds with real futures.
5. A change proposed from losses may only come from losses that closed before the border of that round; a later loss waits with its proposal and is named. Later losses do count as rows in the version of today (1).

**Version 3:** blocks of four weeks instead of single weeks or trades (A1 point 3, C, D4), no exception for a tie (D), arms decide before the limits (D), E5. Also fixed by it: a line's exact setting must have a real, finite result above 0; neighbours must exist and be counted, except for a rule without numbers; "Bitcoin or Ether rule" means only those two coins.
