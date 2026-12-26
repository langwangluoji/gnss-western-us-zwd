# Spatial diagnostics after the western-site release

Run `python -B experiments/us/20261226_spatial_audit/audit.py` with Python 3.11+ and LF line endings. The script reads three [released tables](../20261225_field_learning/evidence/), checks their digests and prints three blocks. These are descriptive, post hoc summaries of fixed scores. The original primary endpoints and comparison families remain unchanged. No new observations, fitted models or confidence intervals enter this calculation.

## Pairwise errors by distance

Within each [distance band](../20261225_field_learning/structure_plan.json), square the RMSE of differences between the two sites in a pair for each fit. Subtract the graph result from matched attention. A positive value favours the graph. Average these MSE differences across fits and weight the bands by the number of valid pair–issue records. Each distance interval excludes its lower endpoint and includes its upper endpoint. The script checks the four shortest bands against the separately released result through 150 km.

At issue, the 579,503 records through 150 km account for 4.38% of the records. The MSE reductions in this group are +8.461 and −4.525 mm² for seeds 17 and 42. The two-fit average is +1.968 mm² compared with +17.168 mm² at larger separations. The short-distance group contributes 0.52% of the net reduction in the sum of squared pair errors. Signed contributions can fall outside 0–100%. The distance measures separation between two verification sites. Distances to the reporting network answer a separate question.

The station and station_month rows remove means separately from predictions and observations for each receiver, either over the whole sample or within each calendar month pooled across years. Such centring uses verification outcomes solely as a diagnostic. Shared sites and repeated issues induce dependence among pairs.

## Interaction in the field error

The [field projection](../20261225_field_learning/spatial_projection_plan.json) weights issues equally and requires complete seven-hour trajectories. The G × Q interaction compares the effect of enabling station messages with and without query scoring, averaged over height settings. At issue, the centred spatial component contributes 12.118 of 15.179 mm² (79.84%) to the interaction. This ratio describes the point estimates. The support, weighting and model contrast differ from the pair analysis.

## Location relative to the reporting network

The last block subtracts matched attention from the full graph in millimetres. A negative value favours the graph. [The stratum scorer](../20261225_field_learning/strata.py) uses the same eligible records for the mean of station RMSEs and for the square root of pooled MSE. Each site needs 120 records overall at the lead and ten within the stratum. A site can change strata over time. At issue the two differences outside the reporting convex hull are +0.576 and −0.500 mm respectively. Both unequal counts and the order of averaging and taking the square root matter. The original station-average endpoint retains priority.
