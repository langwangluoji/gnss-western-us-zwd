# Empirical zenith wet delay at previously evaluated locations

This is a post hoc analysis of **0 h reconstruction** within the western study window.
It reuses the released observational masks and forecast files from
[the field experiment](../20261225_field_learning/). No model was fitted, no new sites
were released and the original six primary comparisons and 56-estimator catalogue are unchanged.
The two samples have distinct targets and observation schedules.

## Results

Station-macro RMSE in mm. Compute RMSE within each station and fit first,
then average with equal station weights and finally across fits.

| Available information | Estimate | GNSS, 148 sites | IGRA, 19 sites |
|---|---|---:|---:|
| 1° seasonal grid | GPT3 + Askne–Nordius | 31.919 | 35.348 |
| 1° seasonal grid | GPT3 + Saastamoinen wet term | 34.369 | 40.468 |
| Current reports | Fixed height-adjusted ordinary kriging | 12.673 | 14.475 |
| Grid and current reports | Askne–Nordius + kriged residuals | 12.084 | 13.245 |
| Grid and current reports | Saastamoinen + kriged residuals | 12.027 | 13.949 |
| Reference histories and geography | Kriging + XGBoost | 11.129 | — |
| Reference histories and geography | Matched attention | 11.124 | — |
| Reference histories and geography | Full graph (111) | 10.729 | 12.849 |
| Same profile as verification | Saastamoinen with launch-level measurements | — | 29.345 |

Dashes indicate unevaluated combinations. Differences across input groups include
changes in available information. These comparisons cannot isolate a network component.
The original [adaptation scores](../20261225_field_learning/evidence/adapt_scores.csv)
also include kriging tuned with 2024 reference folds (west, wide, all, 11.381 mm at issue).

* GNSS uses 264,853 pairs from 2,676 issues in January 2025 through October 2026, with
  182 scheduled reference codes. The clock for the empirical background is the UTC
  bin midpoint. Changing to the bin start shifts each background score by less than 0.002 mm.
* IGRA uses 39,438 launches in 2022–2025. The original 2 km exclusion leaves 179
  reference codes. GPT3 is evaluated at each release minute for the query and all
  selected references. Hourly GNSS products may include minutes after release.
  This is same-hour reconstruction. The launch-level diagnostic uses the temperature
  and vapour pressure of the profile that also supplies the verification integral.
  It is separate from the no-target-measurement experiments.
* GPT3 provides seasonal meteorology from location, ellipsoidal height and UTC time.
  Askne–Nordius uses GPT3 vapour pressure, weighted mean temperature and decrease factor.
  The Saastamoinen zenith wet term is 2.277 e (1255/T + 0.05) in mm with T in K and
  e in hPa. Neither includes the hydrostatic component. For a background B, add to
  B at the query the ordinary-kriging weighted sum of current reports minus B at each
  reference, lifting each residual by exp(clip((h_ref − h_query)/2200, −1, 1)) with
  heights in metres. Use the 24 nearest reporting codes, 250 km exponential scale and
  0.01 diagonal addition. The zero-background calculation is checked against the archived
  prediction on each sample.
* GOL2 and GOLD coincide at the stored horizontal precision. NumPy builds can order
  exact ties differently. The two small tie manifests preserve the original choice at
  positions 24–25 in lexicographic order of reporting mask and query index. The mask and
  tied-index signature must match. No verification labels enter this operation.

The graph minus corrected Askne–Nordius and graph minus corrected Saastamoinen
contrasts were −1.354 [−1.871, −0.837] and −1.298 [−1.868, −0.727] mm at GNSS sites.
Corresponding differences were −0.396 [−1.449, 0.658] and −1.100 [−2.612, 0.413] mm
at radiosonde sites. Intervals are simultaneous within each separate post hoc family
of four differences (graph and fixed ordinary kriging crossed with the two corrected
backgrounds). A maximum absolute standardised deviation is used for each family.
The graph contrasts both include zero at radiosonde sites. All 4,096 draws are paired.
The GNSS procedure resamples 14-day blocks and 200 km squares. The IGRA procedure
resamples 14-day blocks and sites. The lo and hi fields are pointwise percentiles.
The sim_lo and sim_hi fields report simultaneous limits where applicable.

## Reproduction

Use the field study Python environment. From this directory the following commands
run the grid download, unit and aggregate consistency tests, and render the two
comparison figures. The grid is fetched only on explicit invocation and checked by
SHA-256. The tests that require it are skipped when it is absent.

```text
python -B gpt3_baseline.py
python -B -m pytest -q -p no:cacheprovider .
python -B comparison_plots.py /path/to/local/plots
```

The observational replay additionally requires the original private field cache
(ZWD_FIELD_CACHE), historical hourly series, station metadata, profiles and released
predictions. Invoke these scripts in order from the repository root, using paths under
experiments/us/20261227_zwd_baselines. No access to unreleased targets is needed.

1. gnss_0h.py checks the primary mask, five archived point scores and the full
   graph's paired draws. gnss_metrics.csv includes height strata, mean absolute error,
   bias (estimate minus verification) and the separately labelled pooled RMSE.
2. sounding_surface.py checks the release clock, moisture and height against the
   original integrated profiles and writes launch-level inputs to the private cache.
3. sounding_scores.py checks 12 archived results and writes uncorrected scores, site
   summaries, support sensitivities and pointwise intervals. The signed height segment
   is evaluated as a separate launch-level sensitivity.
4. sounding_residual.py replays the original reference availability and scores the
   corrected estimates on all 19 sites and the 16 with at least 120 launches.
   Its output includes paired contrasts in sounding_residual.csv.

## Sources

- [TU Wien grid and reference code](https://vmf.geo.tuwien.ac.at/codes/) and
  [Landskron & Böhm 2018](https://doi.org/10.1007/s00190-017-1066-2).
- [Askne & Nordius 1987](https://doi.org/10.1029/RS022i003p00379), equation 22,
  with TU Wien asknewet constants. On 72 regional test cases our wet delays agreed with
  the MATLAB reference to within 10⁻⁹ mm.
- [Saastamoinen 1972](https://doi.org/10.1029/GM015p0247) and the
  [RTKLIB wet-term convention](https://github.com/tomojitakasu/RTKLIB/blob/rtklib_2.4.3/src/rtkcmn.c#L3714).
- [NGL troposphere products](https://geodesy.unr.edu/) and
  [NOAA IGRA](https://www.ncei.noaa.gov/products/weather-balloon/integrated-global-radiosonde-archive).
  The local manifests record input hashes. The grid, observations, per-launch cache,
  fitted weights and prediction arrays are excluded from this directory.
