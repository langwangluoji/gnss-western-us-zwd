# Forecasting wet delay at sites without local observations

A forecast starts after nominal UTC day 0 and predicts the 90 following daily means. Reference station ZWD and its availability provide the changing inputs. The model also knows the calendar and static geography. No target observations are supplied to the forecast. Each new day can start a separate forecast. The 90 values within any one forecast have a common cutoff.

## Reproduce the numerical summaries

The [NGL-only training and prediction replay](ngl_replay/) reconstructs 334,506 examples from public reference archives and independently scores four forecasts on the two western site lists.

Use a checkout containing the adjacent experiment folders. From the repository root run the following with Python 3.10 or later. The default checks need only the tracked files and the standard library. The optional history check uses a recent Git with `--no-lazy-fetch` and the six local commits listed below.

```powershell
$ev = "experiments/us/20261225_forecast_evidence"
python "$ev/reproduce.py"
python "$ev/test_reproduce.py"
python "$ev/reproduce.py" --history
```

[reproduce.py](reproduce.py) prints a JSON report. It compares the checked-out sources with the six prediction seals, allowing a checkout to convert LF and CRLF in text files. The history option verifies the original Git blobs byte for byte. The calculations use annual summary rows, count eligible cases, combine the regional lists, check the daily criterion, reconstruct gains and reconcile secondary analyses. They do not refit the models or regenerate confidence intervals from individual observations. The uncertainty limits in these checks come from the recorded paired resamples.

With the original local products present, append `--retained ARTIFACT_ROOT AUXILIARY_ROOT`. The first directory contains `horizon90`, `transfer90` and `prospective`. The second contains `issued`, `distribution`, `contrast`, `pacific`, `stable_cycle` and `center`. This option reads 7,250 retained files totalling 28,970,642,265 bytes in the study snapshot. Some ledgers count forecasts only. Others include metadata, fitted parameters and calibration files. This operation uses the published file digests without fetching data or changing the archives. Verification of the future observation period is a separate operation.

## Western results

The original 222 target identifiers represent 218 physical groups in the western United States and Mexico. There were 185–192 eligible targets per year from 2022 through 2025. The additional list of 100 western targets provides a separate spatial check. The annual seasonal fit uses earlier reference data. Split combines a fast response to recent observations with a slow correction. Hold persists the day-0 estimate at the unobserved location. Errors below are in mm.

| Quantity | Eligible site–issues | Hold | Seasonal | Split | Seasonal minus split | Joint 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Day 30 | 198,335 | 43.757 | 30.346 | 30.331 | 0.0145 | [−0.090, 0.119] |
| Day 90 | 198,770 | 55.706 | 31.507 | 31.463 | 0.0439 | [−0.033, 0.121] |
| Days 1–30 mean | 195,481 | 29.685 | 14.332 | 13.798 | 0.5332 | [0.216, 0.851] |
| Days 1–90 mean | 194,532 | 35.166 | 9.695 | 9.588 | 0.1070 | [0.00038, 0.21355] |
| Days 31–90 mean | 195,236 | 40.197 | 10.925 | 10.901 | 0.0244 | [−0.101, 0.150] |

For a window, average the prediction and observation over the same available dates, requiring at least 80% of the dates. Compute RMSE across issues at a site in one year. Average the RMSEs over sites, then years. GNSS eligibility requires 180 observed days and 30 usable issues for the endpoint. The sounding thresholds are 60 paired days and 10 usable issues. The lead-specific probabilities and the tests of complete windows use separate masks.

The [five-contrast family](../20261224_horizon90/evidence/block_windows.csv) uses 3,999 paired resamples of years and circular 90-issue blocks. The 90-day mean interval includes zero with 30- or 120-issue blocks. In the [daily family](../20261224_horizon90/evidence/block_daily.csv), days 1–3 have positive simultaneous lower limits against both seasonal and persistence baselines and positive gains in at least three years for each. This is a criterion for this sample and these forecasts.

## How to trace the comparison

| Question | Study design or code | Numerical evidence |
| --- | --- | --- |
| How was a forecast built without target history? | [Issue and inputs](../20261224_horizon90/forecast_plan.json), [history construction](../20261224_horizon90/state.py), [model selection](../20261224_horizon90/selection_plan.json) | [Annual errors](../20261224_horizon90/evidence/windows_original_years.csv), [single-origin replay](../20261224_horizon90/cutoff_audit.csv) |
| Does keeping the first week explain the improvement? | [RMSE identity](../20261225_window_skill/rooted.py), [timing controls](../20261225_window_skill/design.json) | [Replacements and cross-products](../20261225_window_skill/western/summary.csv), [moving windows](../20261224_horizon90/audit/lead_by_duration.csv) |
| How strong are the late corrections elsewhere? | [Transfer](../20261225_transfer90/evaluation_plan.json), [calendar alternatives](../20261225_calendar90/protocol.json), [Pacific design](../20261225_pacific90/protocol.json) | [Replication](../20261225_transfer90/evidence/primary_intervals.csv), [calendar scores](../20261225_calendar90/evidence/), [Pacific scores](../20261225_pacific90/evidence/) |
| What if the model is trained across regions? | [Pooled response](../20261225_transfer90/response_plan.json), [paired comparisons](../20261225_matched_networks/analysis.json) | [List by year](../20261225_matched_networks/evidence/annual.csv), [simultaneous intervals](../20261225_matched_networks/evidence/intervals.csv) |
| Are the results robust to the seasonal curve? | [Same first seven days](seasonal_robustness/design.json), [age of data](data_age/design.json) | [Four seasonal comparators](seasonal_robustness/evidence/intervals.csv), [age sensitivity](data_age/evidence/annual_mean.csv) |
| Does the forecast predict year-to-year changes? | [Paired calendars](calendar_changes/design.json), [a partial 2026 check](../20261225_stable_cycle/protocol.json) | [Pair terms](calendar_changes/evidence/differences.csv), [joint decisions](../20261225_stable_cycle/evidence/decision.csv) |
| Can the short response be improved? | [Recentring and shrinkage at new sites](../20261225_recentered_response/design.json) | [Intervals](../20261225_recentered_response/evidence/intervals.csv), [all decisions](../20261225_recentered_response/evidence/decisions.csv) |
| Do the soundings agree? | [Integration](../20261224_horizon90/soundings.py), [same launches](launch_check/sounding_export.py), [nearby receivers](../20261225_sonde_matching/protocol.json) | [Historical matches](launch_check/counts.csv), [annual scores](launch_check/annual.csv), [pressure and height](../20261225_sonde_matching/pressure/evidence/forecast_summary.csv) |
| What is covered by a 90% interval? | [Marginals](../20261224_horizon90/probability_plan.json), [rank dependence](../20261224_horizon90/dependence_plan.json) | [Complete trajectories](../20261224_horizon90/evidence/dependence.csv), [simultaneous coverage](../20261224_horizon90/evidence/simultaneous_paths.csv) |

The original split response on days 1–7 followed by the seasonal curve reduces 30-day mean RMSE by 0.538 mm. A separate pooled model, called `short` in the matched study, estimates seven responses using examples from three training regions. It returns to the seasonal estimate on day 8. Across 608 other target locations in 11 lists, its 30- and 90-day gains were 0.250 and 0.053 mm. Equal weights first combine the two western lists and the two Japanese lists within their respective regions. The nine regional means then carry equal weight. The Pacific comparison had four lists with its own fixed contrasts. It forms a subset of the nine-region synthesis.

The seasonal comparator affects the western 90-day result. Keeping the original split forecast intact and comparing it with a longer-history seasonal estimate or a fitted mixture yields −0.011 and −0.155 mm. The paired-calendar comparison further separates a change in the seasonal level from the response to new observations. These post hoc analyses reuse weather years. They do not supply new independent weather samples.

## Chronology and data attribution

Each entry below identifies an earlier commit containing the seal and analysis rules for one stage. The receipt links are in the later checkout. Stages were sequential. Observations from one stage could influence the design of the next. Some target locations, years and products were already known in earlier work.

| Stage | Pre-evaluation commit | Opening record |
| --- | --- | --- |
| Original western comparison | [86172a593d](https://github.com/langwangluoji/gnss-western-us-zwd/commit/86172a593d645dd602c25290e03c9a650fd76d10) | [Western receipt](../20261224_horizon90/release_receipt.json) |
| Three transfer networks | [77af9845e1](https://github.com/langwangluoji/gnss-western-us-zwd/commit/77af9845e15e9dfb0edbd1a865197af2f2df73aa) | [Transfer receipt](../20261225_transfer90/release_receipt.json) and [sounding corrections](../20261225_transfer90/errata/) |
| Four calendar regions | [f38e871553](https://github.com/langwangluoji/gnss-western-us-zwd/commit/f38e87155362ca4b1766d1701b29ca5d5b3d539c) | [Calendar receipt](../20261225_calendar90/release_receipt.json) |
| Four Pacific lists | [6abc842538](https://github.com/langwangluoji/gnss-western-us-zwd/commit/6abc8425387abd4bdef5783f731c5963b39efc57) | [Pacific receipt](../20261225_pacific90/release_receipt.json) |
| Partial 2026 | [67cc5d0edc](https://github.com/langwangluoji/gnss-western-us-zwd/commit/67cc5d0edcbf8fe54366e5bca489691d1c33629b) | [Stability receipt](../20261225_stable_cycle/release_receipt.json) |
| Further 152 sites | [1b1f66ee62](https://github.com/langwangluoji/gnss-western-us-zwd/commit/1b1f66ee62b590af016c3e0f874d68513173c0b5) | [Recentring receipt](../20261225_recentered_response/release_receipt.json) |

The [source inventory](replication/inventory.json) counts distinct downloaded station-years before quality control. The [site list](replication/stations.csv), [DOI crosswalk](replication/attribution.csv) and [credits](replication/credits.csv) distinguish station codes, downloaded products and DOI acknowledgements. [Source separation](separation.csv) distinguishes the candidate reference layout, the eligible subset and the wider source pool.

Evaluation data come from [NGL IGS20](https://geodesy.unr.edu/gps_timeseries/IGS20/trop/) and [IGRA](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/). The historical radiosonde cross-check used [Zheng et al.](https://doi.org/10.5281/zenodo.5854312). The local CAS_AIR training files have [input records](../20261224_horizon90/cas_development.csv) but their persistent identifier and redistribution terms remain unresolved. Raw records, numerical forecasts and fitted weights remain local. Reproducing the historical fit requires that specific source archive. The [western study](../20261224_horizon90/) describes the original build stages. Use a separate working copy for any reconstruction.

Both GNSS products are processed archives. A timing check on reference timestamps cannot establish real-time availability. The [forward issue](../20261224_prospective/) covers 25 December 2026 through 24 March 2027 at 341 western locations including 19 sounding sites. Its latest reference day was 12 December 2026. The forecast and a secondary calendar-centred distribution have separate digests. Accuracy is pending in the recorded issue. The [verification procedure](../20261224_prospective/verification_plan.json) requires the full observation period, including the nominal 00 UTC launch of 25 March 2027.
