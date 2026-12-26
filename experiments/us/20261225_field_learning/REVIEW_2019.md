# Additional western development checks

These are follow-up analyses after inspection of the 2019 results. The reference histories, features, masks and fitted networks stay fixed. The separate 150-location evaluation has no role in these computations.

## Reproduction

Run the scripts from the repository root using the relative paths under experiments/us/20261225_field_learning. The original archives and ZWD_FIELD_CACHE must be available. Use one BLAS thread. The neural comparison uses the PyTorch environment on CPU. Include src and the root on PYTHONPATH.

| File | Inputs and outputs |
| --- | --- |
| review_classical.py --write | Instantaneous inverse-distance and kriging controls on the three original layouts per density. The neural comparator has history. Four simultaneous contrasts at 182 references exclude the nearest-neighbour diagnostic. |
| review_ml.py --write | Fixed-weight replay and archived predictions for sixteen neural configurations. See review_ml_plan.json for training conditions, selection of the order-two bandwidth on development data and per-endpoint interval families. |
| review_structure.py --write | Seven retrained factorial effects with paired 4,096-draw intervals at three block scales and two station eligibility thresholds. Simultaneous intervals refer to the seven terms within each setting. No inference across settings. Raw semivariance and symmetric pooled correlations use equally weighted valid pairs and average member statistics. |
| review_crossfit.py --write | Fix the continued graph, divide 180 ordered 2019 issue times in half and purge entire input-to-target intervals that intersect the assessment block. Refit scales and kernel coefficients on the other 84 issues. Report both forward and reverse directions. The latter tests temporal transport retrospectively. |

The eligibility threshold of 120 counts valid records per lead. For a within-issue temporal comparison a station qualifies at both leads, then contributes the issues observed at both. A spatial pair qualifies separately at the stated lead. A binned correlation symmetrises each pair by inserting both orders. It contains differences in the climatology of sites and seasons. Each semivariance is half the mean squared difference. The cross term is the mean product of the predicted and residual differences, with residual equal to observation minus prediction. Individual pair counts do not measure the number of independent weather events.

The temporal calibration check uses all complete site trajectories at each assessment issue. Each of the two seeds and three 182-reference layouts has equal weight. All six covariance laws share the same calibrated single-site distributions within a fold. For the interval on the equal-site mean the score is interval width plus 20 times the distance of the observation outside the interval, in mm. The joint negative log density uses all seven hours and is reported per scalar in nats for delays in mm. Lower scores are better. The architecture, spatial dictionary and diagnostics had been explored in this year, so these are within-development checks.

Training was interrupted on 26 December. Archived routing and supplementary training have a serial continuation with software pacing and periodic telemetry. The original 26,000-step end points, optimiser states, paired schedules and member list stay fixed. The capacity estimate used two simultaneous workers and does not represent elapsed completion time after the interruptions. A checkpoint without its full completion receipt is excluded from all estimates.
