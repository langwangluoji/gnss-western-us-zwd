# Comparing increment errors with a shared anchor and issue

At issue, the graph had 0.032 mm more within-month increment error than matched attention over the shortest separations and 0.389 mm less at 150–300 km. The difference persisted when the two increments shared an anchor, an issue time and the observations used for monthly centring.

| Lead | Near Δ (mm) | Distant Δ (mm) | Near Δ minus distant Δ (mm) | Difference in relative changes (percentage points) |
|---|---:|---:|---:|---:|
| 0 h | +0.032 | −0.389 | +0.421 [0.286, 0.562] | +3.97 [2.81, 5.09] |
| 6 h | −0.015 | −0.302 | +0.287 [0.179, 0.394] | +1.65 [0.94, 2.32] |

Δ is graph RMSE minus attention RMSE. The relative change divides Δ by the attention RMSE in each distance band. [Scores](scores.csv) express relative changes as fractions. We pooled weighted squared errors within each fit before taking the square root, then averaged [fit RMSEs](fits.csv) over seeds 17 and 42.

We designed this [post hoc check](plan.json) after inspecting [unmatched pair results](../20261228_spatial_increments/README.md). Both ends of each of 32 near pairs (0–25 km) served as anchors. Each of the 41 distinct anchors could have multiple nearby partners. For each directed near pair and issue, we split one unit of weight among all eligible distant partners (150–300 km from the anchor). The lower distance boundaries are open. Each triple needed six common observations in the UTC verification year and month. Observed and predicted increments each used their own mean over those common times.

[Support](support.csv) comprised 58,800 directed near-pair issues at 0 h and 58,772 at 6 h. Each lead lost two directed pair issues relative to counting the original eligible near pairs in both directions. The pointwise 95% intervals use 4,096 paired 14-day time-block draws with masks, monthly centres and partner weights fixed. The comparison controls the anchor and timing. Other partner characteristics, terrain and network density can still differ. Shared receivers preclude treating the triples as independent spatial samples.

## Reproduction

From the repository root with NumPy, pandas and SciPy, run `python -B experiments/us/20261228_matched_triplets/verify.py`. This reproduces all 20 estimates and intervals from [block sums](block_sums.csv). Each row gives the number of directed pair issues and eight weighted sums of squared errors.

With `ZWD_FIELD_CACHE` set to the original released field cache, run `python -B experiments/us/20261228_matched_triplets/triplets.py --write` to regenerate the tables. Run the verifier with `--local` for a separate calculation that centres station errors on each triple's common times before differencing.
