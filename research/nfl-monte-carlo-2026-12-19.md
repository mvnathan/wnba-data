# NFL season-to-date replay — 2026-12-19

Frozen December 19 analysis, not production output and not a record of bets. The current-production-family forecast is reconstructed chronologically from scores through each target's previous NFL week. It is not claimed to be exactly what was first published at the time. The source is the pinned 18:05 UTC nflverse fixture/results/market snapshot; the only eligible games were NFL regular-season finals before December 19, last played December 17. No market fields entered any forecast. Historical moneylines/lines have no per-quote timestamp and cannot substantiate availability, closing-line value, or ROI.

Run: `PYTHONPATH=. python scripts/research_nfl_monte_carlo.py`. Only pandas/NumPy and already-versioned forecast modules; no production changes. The script downloads a checksum-pinned source (or accepts those identical bytes via `--games-csv`) and prints structured JSON.

## Primary comparison
209 games; one actual tie is excluded from all win probability and winner metrics, but included in score errors and coverage.

| Method | Correct winners | Brier | Log loss | Margin MAE | Total MAE |
|---|---:|---:|---:|---:|---:|
| V2 production-family direct | 137/208 (65.9%) | .22367 | .63847 | 9.97 | 11.33 |
| Same forecast + 20,000 paired residual draws | 139/208 (66.8%) | .22320 | .63755 | 9.98 | 11.33 |
| Historical market (no-vig paired moneylines; matching spread and total) | 140/208 (67.3%) | .20825 | .60388 | 9.37 | 10.58 |

Raw model-vs-line grading: 96 wins, 106 losses and 7 pushes on spreads; 97 wins and 112 losses on totals. These are directional comparisons, not price-conditional picks, and no published wager history is inferred.

The one candidate draws paired margin and total residuals with replacement from strictly earlier weeks after a minimum of 30 settled games. The warmup is 2024, 2025 is a stability check, 2026 is the main read. Seed 20261219; raw model probability vs empirical home-side margin probability, allocating half mass to exactly zero simulated margin. Score points are the simulated medians; empirical intervals retain the joint residual dependence, without assuming Gaussian tails. Exact enumeration of the same residual distribution checks simulation noise: 139/208, Brier .22327, log loss .63766. No positive result owes to using random numbers rather than enumerating the distribution.

Paired week-block 95% intervals for simulation minus direct baseline: Brier [-.00360, +.00350]; log loss [-.00751, +.00747]. Nominal 80% margin and total intervals covered 78.5% and 76.1% respectively, with average widths 35.3 and 33.4 points. In the 2025 stability check, winner accuracy actually fell from 63.1% to 60.5%; Brier and log loss were practically unchanged. Early-season archived game rows provide actual QB names but cannot independently prove issue-time availability. A QB-hidden sensitivity (and weeks 5+ subgroup, where this input is unused) does not change the conclusion. There is no demonstrated improvement to justify forecast changes or market claims. Keep the approach in shadow and prioritize prospective logging of source/observed timestamps, frozen pre-kick model and exact both-sided quote, and schedule-aware data freshness, before retesting calibration.

The older 577-game comparison report is a different evaluation window; it only includes 33 2026 games and does not describe season-to-date performance.
