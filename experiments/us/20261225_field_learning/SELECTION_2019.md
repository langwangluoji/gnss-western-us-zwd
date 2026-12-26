# Sensitivity of the 2019 reconstruction ranking

The preselected full graph (111) remains the primary model under the fixed evaluation plan. The question here is how its error compares with the lowest observed error when the analysis includes close variants. This post hoc screen combines 35 methods in the original development table and the four completed routing controls. It covers the archived configurations in those two tables only. Some controls deliberately restrict the training region, observations or architecture.

| Scheduled references | Graph RMSE | Rank of graph among 39 | Lowest observed RMSE | Configuration | Change from graph | Simultaneous 95% interval |
|---:|---:|---:|---:|---|---:|---:|
|91|10.461|9|10.441|010|−0.020|[−0.205, 0.166]|
|182|9.357|10|9.318|Relative coordinates|−0.039|[−0.220, 0.142]|
|363|8.378|5|8.339|Relative coordinates|−0.039|[−0.190, 0.112]|

All errors and changes are in mm. Configuration 010 uses query scoring with reference messages off and a fixed height scale. The relative variant removes the two absolute horizontal coordinates from the geographic encoder and history gate. It keeps relative distances, displacements and terrain.

We used the same 211 receivers, 180 issues and 33,214 available observations, computing station-macro RMSE for each layout and fit before averaging two seeds and three layouts per density. One common set of 4,096 paired 14-day and 200-km block draws spans all 114 alternative-minus-111 comparisons. The 95th percentile of their maximum absolute standardised bootstrap deviation is 3.746. Individual intervals are also included in [the table](review_selection.csv). No simultaneous interval lies wholly below zero. The data do not establish equivalence or a unique optimum.

Run [review_selection.py](review_selection.py) with the original 2019 residual files and one BLAS thread. The script cross-checks all 702 scores against the archived per-layout values before writing the 117 rows. These results use no unseen-site outcomes and leave the six primary comparisons intact.
