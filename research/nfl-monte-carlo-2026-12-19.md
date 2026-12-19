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

## Stronger check: actual issued forecasts, separate matched cohort

Using 67 immutable Git commits (through December 19 18:15 UTC), take the earliest available archived production v2 projection whose generation **and** publication both precede kickoff. Of 209 season-to-date finals, 172 had eligible archived forecasts from September 27 through December 17. The matched no-vig market and direct model each selected 116 of 171 non-ties correctly, but market Brier was .20474 vs model .21951. Market log loss .59508 vs .62985. These historical archive quotes do not have a verified source quote timestamp. Earliest archive is not proof of earliest-ever forecast.

Run `PYTHONPATH=. python scripts/research_nfl_issued_replay.py`. To replay on actual published forecasts with an archive-only pool, first warm up to 30 earlier-week outcomes. A prior residual is eligible only if at least 24h after its archived kickoff and **before the focal issuance**; one cannot make a same-week residual eligible. This yields 141 matched finals October 8–December 17, 140 non-ties for win metrics. The forecast and the market are evaluated on the exact same matched games.

| Method (matched actual issued forecasts) | Correct winners | Brier | Log loss | Margin MAE | Total MAE |
|---|---:|---:|---:|---:|---:|
| Direct archived forecast | 95/140 (67.9%) | .22245 | .63624 | 10.41 | 10.86 |
| Same forecast + paired residual draws | 82/140 (58.6%) | .22869 | .64882 | 10.58 | 10.78 |
| Historical archived no-vig market | 99/140 (70.7%) | .19864 | .58259 | 9.33 | 10.54 |

Exact empirical probability gives 83/140 and Brier .22867. The paired week-block intervals for change versus direct are [-.00698,+.02104] (Brier) and [-.01550,+.04358] (log loss). Nominal 80% intervals cover just 68.8% of margins and 75.9% of totals; this short archive-only residual pool is not adequate for calibrated interval display. The actual issued replay does not confirm the small favorable differences in the broader reconstruction. Do not promote the candidate, and favor prospectively frozen roll-forward evaluation.
