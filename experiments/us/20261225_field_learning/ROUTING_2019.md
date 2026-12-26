# What does the graph use to score a station?

We fitted the four extra variants in [the key and query plan](route_plan.json) at two seeds. Both original 101 and 111 fits enter the same comparison. The interrupted shared-query run resumed from the 17,000-update checkpoint with its original schedule. Every completed member has 26,000 updates. The [training and forecast hashes](route_issued.csv) cover all eight additional fits. No observation at any of the 150 verification locations enters the results below.

We kept the graph messages and height correction active. The edge key encodes relative location, log range, elevation difference and report age. The node key encodes station state. The two keys enter the scoring dot product additively. The changes in station-macro RMSE include retraining, normalisation and interactions with the rest of the model.

| Inputs to the score | 91 references | 182 references | 363 references |
| --- | ---: | ---: | ---: |
| Neither key | 11.170 | 9.995 | 9.048 |
| Edge only | 10.515 | 9.349 | 8.343 |
| Node only | 10.865 | 9.732 | 8.800 |
| Both | 10.461 | 9.357 | 8.378 |
| Edge only with shared vector | 10.566 | 9.424 | 8.474 |
| Both with shared vector | 10.444 | 9.355 | 8.432 |

The numbers are 2019 reconstruction errors in mm, averaged over two seeds and three layouts after scoring. At 182 references we obtain the following signed changes (on minus off). The three intervals use simultaneous 95% coverage across the main effects and interaction for this setting, with 4,096 matched draws of space and time blocks. These are development comparisons, conditional on the fitted members.

| Contrast | Change (mm) | Simultaneous interval (mm) |
| --- | ---: | ---: |
| Edge, averaged over node settings | −0.510 | [−0.692, −0.329] |
| Node, averaged over edge settings | −0.127 | [−0.249, −0.006] |
| Edge × node | 0.270 | [0.081, 0.458] |

With the edge key already present the change due to the node key was 0.008 mm (pointwise interval [−0.061, 0.077]). With both keys present a conditioned vector changed RMSE by 0.002 mm relative to a learned shared vector (pointwise interval [−0.062, 0.063]). Shared vectors retain adaptive displacement, station states and lead dependence elsewhere. The largest estimated contribution comes from relative geometry and age combined. The comparison does not separate the elements of this key or identify advection.

[Member and layout scores](route_development.csv) and [paired intervals](route_development_ci.csv) include all horizons. Run `route_scores.py` with the original training receipts to reproduce these development tables. The test of G × Q in [the full factorial panel](REVIEW_2019.md) refers to different switches.
