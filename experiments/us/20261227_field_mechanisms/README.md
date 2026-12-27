# Where sparse GNSS observations constrain a wet-delay field

[Spatial reconstruction and frozen verification](../20261225_field_learning/evidence/) · [Empirical comparisons](../20261227_zwd_baselines/) · [Daily forecasts](../20261224_horizon90/)

These follow-ups use the original western window (25–50° N, 125–110° W). The primary comparisons, station assignments and predictions from the earlier study are unchanged. These are development and retrospective analyses. Previous scores were visible when we chose the questions. No new test set was opened. All uncertainty intervals condition on the fitted networks. The exploratory families below are separate and do not control error across the full research programme.

## Findings and decisions

| Question | Sample and comparison | Evidence | Decision |
|---|---|---|---|
| What happens when close stations disappear? | 2019, 60 eligible physical query groups, 64 valid reporters for each query. Replace nearest six with ranks 65–70. | [RMSE +4.121 mm, simultaneous interval 2.499 to 5.743](support/mask_effects.csv) | Preserve local coverage. |
| Can direction compensate for distance? | Separate 147 eligible groups at interleaved times. Balance bearings within adjacent rank pairs. | [−0.181 mm vs coin and +0.138 mm vs nearest](support/bearing_effects.csv) | Use distance first under this budget. The paired choices have similar mean range. This does not establish an optimum for station deployment. |
| Do extra radius or height corrections transfer? | 120 internal calibration codes in 2018, scored on 211 development codes in 2019. | [Adaptive radius +0.028 mm, physical residual +0.147 mm](support/adapter_effects.csv) | No fitted correction passed the 0.10 mm improvement screen. |
| Does the network need each pathway? | 177 physical groups, 29,698 complete trajectories. | [G × Q at 182 references, 6 h minus 0 h](spatial/interactions.csv) −0.134 [−0.561, 0.293] mm. [Four deletions](spatial/gate.csv) missed the 1% criterion. | Keep the original baseline. These results do not establish the necessity of every component. |
| Does history length depend on observed conditions? | Same trajectories, grouped by recent change at the nearest reporting references or by distance. | [56 paired effects](history/effects.csv), simultaneous intervals include zero. | Keep the original history pathway. |
| Which spatial scales improve? | Complete trajectories, 100 km graph, fixed geographic sample. | [Lowest third of nonconstant modes](spectrum/bands.csv) contributed 5.880 of 7.959 mm² MSE improvement at issue. | Use graph frequency as a measure of spatial smoothness, without assigning a wavelength. |
| Should the predicted mean reproduce all local variance? | 225 verification pairs within 25 km, 35,938 within-month records per layout and fit. | [Restoring variance](spatial/transport.csv) raised RMSE by 0.743 mm. [Refitted sensitivity intervals](spatial/sensitivity.csv) use positive values for improvement. | Stop unconditional amplitude matching. |
| Which vertical response is supported by profiles? | 33,759 matched launches, 15 sites with adequate coverage in each season, 2022–2025. | [Adaptive vs fixed column](vertical/contrasts.csv) −1.659 mm for the lowest 500 m, −0.163 mm for the whole column. [Error cancellation](vertical/decomposition.csv) accounts for most of the difference in squared-error gains. | Keep the flexible graph for surface ZWD. Use the column comparison to interpret the vertical prior. |
| Can predicted uncertainty direct new observations? | Existing 40k model, previously evaluated sites. | [Predicted and realised gains](updates/update_value.csv) vary by layout. [Eight additional reports](updates/choice_value.csv) do not reliably beat geometrical coverage. | Distinguish the benefit of new reports from the update algorithm. Rerunning wins at +5 h. |
| Can a shared forecast error explain undercoverage? | One offset variance fitted to 2024 reference folds, retrospective 2025–26 scoring. | [Mean coverage at issue](updates/offset_scores.csv) 71.97% to 73.36% for nominal 90%. [Fold estimates](updates/offset_fit.csv) are unstable. | Candidate for separate confirmation only. Forecast means remain unchanged. |
| How long is the initial anomaly informative? | Separate closed daily forecasts, 2022–2025. | [Network vs contrast memory](horizon/memory.csv) on day 7 is 0.224 vs 0.043. [Day-3 cutoff](horizon/windows.csv) costs 0.681 mm on the original panel's days 4–7 mean. | Neither cutoff met all tolerances. No daily claim at day 30 or 90. |

## Reading the experiments

- The 26k graph ingests 337 hourly reference ZWD bins including the issue hour, report masks, terrain, geometry and clocks. No query history or future measurements enter inference. Profiles only enter verification. The 40k continuation has its own probability and update scores. A 90-day forecast never receives a subsequent observation.
- Full layouts use 182 scheduled reference codes. The fixed-budget tests select one valid code per physical group and recompute the full graph after each mask. The two bearing tests used distinct physical query groups and distinct issue times. Weather and input histories overlap, and the second design was motivated by the first result. [Plan](support/plan.json) · [Follow-up decision](support/direction_plan.json) · [Geometry in A](support/mask_geometry.csv) · [Geometry in B](support/bearing_geometry.csv).
- Station-macro RMSE takes the square root before averaging station scores. Fits 17 and 42 and three layouts receive equal weight in the 2019 inference panels. In the mask and adapter tables, spatial is pooled error of differences between physical groups up to 150 km apart at issue, increment is pooled error of changes over consecutive hourly leads, and p90 and p95 refer to absolute error. Spectral results weight issues equally. Update statistics use MSE per valid record. The coefficient of a common offset is fitted to uncentred residual products and can reflect shared bias.
- In [adapter strata](support/adapter_strata.csv) zero-based bins start at distances 25, 75 and 150 km, relief 100 and 300 m, height 500 and 1,500 m, coast distance 50 and 200 km, dimensionless slope 0.005 and 0.02, and weighted absolute height difference 200 and 500 m. Month is one-based and week_pair indexes 14-day blocks. The internal name axis_gap denotes weighted unit-bearing concentration. Descriptive subgroup scores did not determine the postprocessing coefficients.
- [Input receipts](support/checks.json) · [Second selection panel](support/bearing_checks.json) · [FP32 sensitivity](support/precision.csv). The largest change in station-macro RMSE for a layout, seed, policy and lead was 0.000676 mm when disabling TF32. Individual predictions moved by up to 0.305 mm. A separate CPU check of selected full-precision outputs differed by at most 0.000130 mm. The scorer's manifest was restricted to its own table prefixes after the second experiment so replays do not capture unrelated files. All numerical tables were replayed unchanged.

## Reproduction

Run from the repository root with LF line endings. Public checks use Python, NumPy, SciPy and pandas. Figures also use Matplotlib. This directory has seven separate numerical checks and one entry point.

```powershell
$study = "experiments/us/20261227_field_mechanisms"
python -B "$study/verify.py"
python -B "$study/figures.py"
```

The figure script regenerates the two analytical figures as PNG, SVG and PDF below the local artifacts directory. The angular sketch is an illustration. All quantitative panels use the aggregate CSV files.

Full replay needs the private parent archives, matching checkpoints, generated core and reference cache documented in the [parent protocol](../20261225_field_learning/). Set ZWD_FIELD_CACHE to that local cache. Use a clean working copy and a separate output location for a new backend. The original runs used PyTorch 2.8.0 with CUDA 12.9, one BLAS thread per job, and an RTX 4060 Laptop GPU. Some scripts enforce exact byte matches to archived predictions and tables. GPU outputs can vary across environments.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B "$study/support/issue.py"
python -B "$study/support/adapt.py"
python -B "$study/support/score.py"
python -B "$study/support/direction.py"
python -B "$study/support/score_direction.py"
python -B "$study/support/precision.py"
python -B "$study/support/replay.py"
python -B "$study/spatial/paired.py" --write
python -B "$study/spatial/scales.py" --write
python -B "$study/spatial/uncertainty.py" --write
python -B "$study/spectrum/spectrum.py"
python -B "$study/history/history.py" --write
python -B "$study/vertical/columns.py"
python -B "$study/updates/offset.py"
python -B "$study/updates/value.py"
python -B "$study/horizon/horizon.py"
```

The study packages contain the individual plans, thresholds and resampling choices. The development screens are engineering decisions for this study. Failure to pass a screen is not a proof of equivalence. No archive of raw station observations, checkpoint, forecast array or manuscript is included.
