# Spatial increments in the western new-site experiment

At issue, the 26,000-update graph recovered 45.5% of the observed semivariance for sites up to 25 km apart. Fixed kriging retained 77.7% but had larger errors in the predicted differences. The graph tracked these differences more closely. The matched attention model achieved similar raw increment errors and slightly smaller errors for within-month fluctuations at this scale.

This [exploratory analysis](plan.json) uses the [previously released western data](../20261225_field_learning/evidence/README.md) and frozen predictions. The original results were available when the analysis was designed. The comparisons describe the existing sample and leave all fitted models and original comparisons unchanged.

## Closest pairs

The first distance bin contains 32 unordered pairs sharing 41 sites. The 29,421 paired records at issue include repeated measurements from those same sites. For within-month comparisons, each pair must have at least six joint measurements in a verification year and month. This leaves 29,401 records in 304 pair-months at issue and 29,387 records in 304 pair-months at six hours. Observations and predictions are each centred on their own means over exactly the same records.

| Lead | Differences | Model | Semivariance ratio | RMS amplitude ratio | Alignment | Increment RMSE (mm) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 h | Raw | Graph | 0.455 | 0.675 | 0.583 | 5.595 |
| 0 h | Raw | Attention | 0.434 | 0.659 | 0.580 | 5.598 |
| 0 h | Raw | Kriging | 0.777 | 0.882 | 0.518 | 6.358 |
| 0 h | Within month | Graph | 0.223 | 0.472 | 0.433 | 4.158 |
| 0 h | Within month | Attention | 0.214 | 0.462 | 0.446 | 4.126 |
| 0 h | Within month | Kriging | 0.361 | 0.601 | 0.398 | 4.330 |
| 6 h | Raw | Graph | 0.401 | 0.633 | 0.537 | 5.825 |
| 6 h | Raw | Attention | 0.409 | 0.640 | 0.541 | 5.808 |
| 6 h | Raw | Kriging | 0.770 | 0.877 | 0.481 | 6.599 |
| 6 h | Within month | Graph | 0.158 | 0.398 | 0.345 | 4.326 |
| 6 h | Within month | Attention | 0.165 | 0.406 | 0.338 | 4.341 |
| 6 h | Within month | Kriging | 0.363 | 0.602 | 0.280 | 4.660 |

At issue the graph's raw increment RMSE differed from kriging by −0.763 mm [−1.004, −0.538] and from attention by −0.003 mm [−0.049, 0.043]. Restricting the graph to the 29,401 records used for centring gave a raw semivariance ratio of 0.454. Removing the pair-month means reduced the ratio to 0.223. The graph's centred RMSE exceeded attention by 0.032 mm [0.009, 0.054] in this bin. At 25–50 and 50–100 km the corresponding differences were −0.100 and −0.135 mm. Pair membership and weather conditions vary across bins.

Within-month alignment for the graph declined by 0.088 [0.069, 0.108] from issue to six hours in the closest bin. Its raw RMSE increased by 0.230 mm [0.172, 0.291]. Restricting both leads to the same 29,045 pair-issue records gave a similar increase of 0.223 mm [0.160, 0.287].

## Definition and interpretation

Each pair contributes one equally weighted record per issue time when both observations are available. Each endpoint must have at least 120 observations at that lead on the original 2,676-issue calendar. All models use the same mask. Distances use the original projected coordinates. Each bin excludes its lower boundary and includes its upper boundary. The eight boundaries after zero are 25, 50, 100, 150, 300, 600, 1,000 and 5,000 km.

Let $y$ and $p$ be the vectors of observed and predicted site differences in a bin, ordered identically. For $n$ records, define

$$
\gamma_y=\frac{y^\top y}{2n},\qquad \gamma_p=\frac{p^\top p}{2n},\qquad
A=\sqrt{\gamma_p/\gamma_y},\qquad \rho=\frac{p^\top y}{\|p\|\|y\|}.
$$

The cosine $\rho$ measures how well the predicted contrasts track the observed contrasts. After centring, it equals the pooled Pearson correlation of the differences. The original table's separate endpoint correlations describe the similarity of the two stations within each field. For each fit,

$$
\frac{\|p-y\|^2}{\|y\|^2}=1-\rho^2+(A-\rho)^2.
$$

For the graph at issue in the closest bin, the raw normalized mean squared error is $0.66952=0.66067+0.00885$. The last term quantifies the error attributable to the scale of this particular prediction relative to its least-squares projection. Its small value indicates limited scope for improvement by a single scalar rescaling. The first term measures the residual for that projection and depends on the chosen prediction. It provides no physical lower bound on achievable error. No rescaling was applied.

Scores and decomposition terms are computed separately per fit and then averaged. For example, the two graph semivariance ratios at issue are 0.48168 and 0.42905. Their mean is 0.45537. Transforming the mean ratio yields a slightly different amplitude from the mean of the two amplitudes. Kriging uses the single height-adjusted field at issue held fixed through six hours.

The intervals are pointwise 95% percentile intervals from 4,096 paired draws over 48 consecutive 14-day issue blocks, with the shorter terminal block retained. Each resampled block carries all stations, pairs, fits and leads. Station coverage, pair eligibility and the empirical centring constants remain fixed. These intervals describe temporal sampling variation conditional on the observed spatial network. They exclude uncertainty from new sites or retraining and have no adjustment for the many exploratory comparisons.

## Reproduction

Use Python 3.11 or later with NumPy, SciPy and pandas. From the repository root, the public check uses only aggregate tables.

~~~sh
python -B experiments/us/20261228_spatial_increments/verify.py
~~~

For local recomputation set `ZWD_FIELD_CACHE` to the original released field cache. The program checks SHA-256 digests against the [evaluation seal](../20261225_field_learning/evaluation_seal.json) and [release receipt](../20261225_field_learning/evidence/release.json). It reads the issued forecasts, reference geometry and released hourly observation matrix. It uses no original station archives.

~~~sh
python -B experiments/us/20261228_spatial_increments/analyze.py
python -B experiments/us/20261228_spatial_increments/verify.py --archive
~~~

The script reproduces the [original raw moments](../20261225_field_learning/evidence/increments.csv) for all 48 combinations of lead, distance and model. The local check independently enumerates the closest pairs, groups them by year and month, and verifies 40 fit-specific results and 40 RMSE intervals. The public check verifies the score identities, support, contrasts and agreement with the published raw summaries. Recomputing interval endpoints requires the private archive.

[Fit-specific scores](fits.csv) · [Mean scores](scores.csv) · [Pointwise intervals](intervals.csv)

The four panels include all raw records, raw records eligible for centring, within-pair year-month fluctuations and raw records common to both leads. In the interval table, lead 6-0 denotes the six-hour value minus the at-issue value. The labels 111-attention and 111-kriging denote graph minus comparator. The integer seed 0 is a placeholder for deterministic kriging.
