# Learning spatial dependence in a western GNSS network

[Frozen new-site results and independent checks](evidence/) · [Prediction manifest](evaluation_seal.json) · [Verify published tables](evidence/verify_public.py)

[Matched controls and uncertainty](REVIEW_2019.md) · [Attention keys](ROUTING_2019.md) · [Choice of architecture](SELECTION_2019.md) · [Within-month spatial differences](ANOMALIES_2019.md) · [Crossed fits and losses](REPLICATION_2019.md) · [Separate new-site protocol](evaluation_plan.json)

The inputs are 337 hourly bins of reference-station zenith wet delay (ZWD), observation masks, station geometry, terrain and clock variables. Each query has geometry but no wet-delay history. One issue produces estimates in mm at the issue time and the next six hours. A separate field model connects the seven-dimensional outputs at multiple locations. The daily 30/90-day and radiosonde evaluations use different populations.

## Run the network without access to observations

Start in the repository root. The example uses the CPU. The tested environment has Python 3.11.13, PyTorch 2.8.0, NumPy 2.3.5, SciPy 1.16.3 and pandas 2.3.3. Preserve LF line endings when checking out the repository because the archived parameter tables and their inputs are verified by byte-level SHA-256 digests.

```sh
python -B experiments/us/20261225_field_learning/walkthrough.py
```

The [example](walkthrough.py) generates 96 reference histories, 12 query geometries and a synthetic supervision array. The forward pass never receives the supervision array. The example computes the gradient of the objective, constructs an 84 × 84 correlation matrix, samples three fields, checks consistency after reordering and removing queries, and checks the factored log score against a direct solve. It uses random neural weights and the published 2019 covariance parameters for an interface test. Its numerical outputs carry no information about prediction skill. Running it creates a single Python model definition in the local artifact folder. The optional `--local-fit 17` and `--local-fit 42` flags require the original private checkpoint files and still use artificial measurements.

[portable.py](portable.py) lists the exact definitions taken from the tracked source files. [inductive.py](inductive.py) adds the switch for the vertical multiplier. [network_trace.csv](network_trace.csv) follows the calls within each model. [network_profiles.csv](network_profiles.csv) reports allocated parameter counts and operations supported by the profiler. The graph has 471,883 parameters. Its shared-history attention control has 472,317.

| Tensor | Shape | Interpretation |
| --- | --- | --- |
| x | B × R × 337 | Reference delays in mm from oldest to latest. NaN denotes an unavailable report. |
| g and q | B × R × 8 and B × Q × 8 | Static descriptors for references and queries. |
| active | B × R | Boolean mask for real reference slots. Pad unused slots with missing reports and finite geometry. |
| hour | B | Integer UTC hours from 1970-01-01. |
| p and s | B × Q × 7 | Return 45p + 80 for the mean in mm. The scale s is already in mm, before lead-wise calibration. |
| r and f | B × Q × 7 and B × Q × 7 × K | Within-site autoregressive parameters and shared factors. |

B is the batch size, R the number of reference slots, Q the number of queries and K the factor dimension (16 in this graph). Use at least 64 reference slots. The first two static channels are projected metres divided by 10⁶. The Lambert conformal conic projection uses WGS84, origin 37.5° N, meridian 117.5° W and standard parallels 30° N and 45° N. The remaining channels are ellipsoidal height divided by 3000 m, east and north slopes multiplied by ten, local elevation standard deviation divided by 500 m, station height above the terrain grid divided by 1000 m and coastline distance divided by 500 km. The terrain derivatives describe a 25 km grid.

## What is held out

The original western window is 25–50° N, 125–110° W. It includes a few border receivers. The hourly evaluation uses locations selected in the 32–49° N part of the window. There are no other evaluation regions in this analysis.

| Records | Role | Input boundary |
| --- | --- | --- |
| 908 fitting codes, 891 physical groups | Fit neural weights in 2016–2018 | Reference and pseudo-query roles vary by example. |
| 223 development codes | Model inspection, covariance fits and controls in 2019 | Three 20% layouts for covariance estimation. Additional densities for the mean estimates. |
| 182 reference codes, 177 groups | Historical and current input for the 2025–October 2026 reconstruction | Later local calibration uses 2024 only and excludes the entire predicted reference group. |
| 150 additional query locations | Spatial verification under the [fixed evaluation plan](evaluation_plan.json) | No histories, no training labels and no post-selection replacement. The weather periods had been examined in earlier work. |
| Local profiles and IGRA | Tests of the vertical response and of integrated delay | Only for verification. |
| Existing daily GNSS and launch panels | Fixed-origin 90-day trajectories | Evaluated separately. No observation updates during a trajectory. |

[Station inventory](western_sources/audit.json) · [Sampling](sampling.json) · [Reference coverage](western_sources/coverage.csv) · [Station credits](western_sources/summary.json) · [Daily evidence](daily_evidence/)

## Analysis map

| Question | Design and implementation |
| --- | --- |
| Which modules improve an estimate? | [Paired graph training](experiment.py), [attention control](attention_model.py), [key and query interventions](route_plan.json), [update paths](pathway_plan.json), [replication and training losses](replicate_plan.json) |
| Which parts of the signal do they recover? | [Error projections](spatial_projection_plan.json), [station and time increments](structure_plan.json), [spatial and temporal sensitivities](jacobian_plan.json), [coherent perturbations](response_plan.json) |
| Does the result transfer within the region? | [Sector holdouts](geographic_plan.json), [reference removals](removal_plan.json), [thinning](thinning_plan.json), [nested observations](information_plan.json), [distribution transfer](distillation_plan.json) |
| Does the list of requested points affect a prediction? | [Masked graph controls](inductive_kriging/), [direction of messages and restriction tests](query_graph/) |
| What changes if all single-site distributions stay fixed? | [Field likelihood](likelihood_plan.json), [coherence](coherence_plan.json), [cross-lag kernels](lag_plan.json), [spectral construction](spectral_plan.json) |
| Are the uncertainty estimates useful? | [Tail families](tails_plan.json), [nonnegative samples](positive_law_plan.json), [marginal calibration](margin_plan.json), [map generation](field_maps/) |
| How well does a change of lower boundary represent measured water vapour? | [Layer integration](vertical_plan.json), [matched profile pairs](layer_pairs_plan.json), [local table interpretation](profile_reading_plan.json) |
| How much temporal information remains over longer windows? | [Western daily checks](western_daily.py), [daily experiments](../20261224_horizon90/) |

## Verification sequence

The [catalogue](catalog.py) fixes 56 primary and control estimates, including trained pairs, fixed estimators and deterministic combinations. [The paired inference plan](inference_plan.json) defines a family of six primary changes at issue time. The [resampling code](resampling.py) uses 4,096 paired draws of 14-day and 200 km groups. Additional mechanism and probability analyses have their own scopes. Timing and differences from earlier designs are recorded in their plan files.

The local workflow needs the archived training arrays, exact checkpoints, reference snapshots and profile files. The public repository retains the code, fitted low-dimensional coefficients, station metadata, source hashes and aggregate evidence. The tested numerical environment also uses Python 3.13.9 for the non-Torch statistics and XGBoost 3.0.5 for the seven boosted residual models. The optional `ZWD_FIELD_CACHE` variable relocates the large archive and prediction cache. Keep the earlier experiment folders in place for source and input checks.

1. Check station roles and geometry, then the reference snapshots. [domain.py](domain.py) has no query-observation reader. [Original training controls](experiment.py) and the separate control trainers write immutable fit receipts.
2. Issue all forecasts, transformations and covariance tables. [seal.py](seal.py) audits source hashes, forecast digests, coverage, raw compressed archives and the repository head. The source revision precedes the standalone evaluation-manifest commit.
3. [release.py](release.py) verifies the published commitment before constructing the verification observations. The hourly screen requires at least six valid five-minute values at a location checked to within 100 m.
4. [holdout.py](holdout.py) separates record checks, point estimates, increments, joint distributions and [numerical reconciliation](numerical_audit.py). Forecasting and training have no part in this stage.

The station endpoint averages within-station RMSEs and then averages the fitted scores. Field energies weight issues equally and use a common receiver set at hours 0 and 6. Spatial structure, the correlation of prediction errors and the distance over which observations influence a network are separate quantities.
