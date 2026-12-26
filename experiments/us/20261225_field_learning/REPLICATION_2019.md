# Sensitivity to initialisation, training order and objective

The [capacity rule](replicate_capacity_plan.json) selected the [24-fit panel](replicate_capacity.json) before these supplementary outcomes were used. Two initialisations (17, 42) crossed with two training schedules (17, 42) give four settings. The two existing diagonal settings remain the primary fits. Fourteen runs filled the off-diagonal cells for six graph variants and matched attention. Ten further runs changed the loss on the diagonal. After interruptions the outstanding fits ran sequentially with checkpoint recovery. Each fit reached 26,000 updates. The planned finish time was exceeded, with the roster and update counts unchanged.

## Which mechanisms transfer across runs?

At 182 scheduled references, 2019 reconstruction RMSE for the full graph averaged 9.354 mm over four settings. The original diagonal estimate was 9.357 mm. In each of the twelve combinations of setting and reference layout, the graph had lower RMSE than matched attention. These combinations share sites, times, starting weights or example schedules. They are dependent observations of training sensitivity.

| Difference in RMSE (mm) | 0 h | Mean of 1–6 h | Pairs ≤25 km at 0 h | Pairs ≤150 km at 0 h |
| --- | ---: | ---: | ---: | ---: |
| Full minus matched attention | −0.396 | −0.364 | −0.200 | −0.279 |
| Full minus graph without station messages | −0.018 | −0.088 | −0.021 | +0.002 |
| Full minus graph without query scoring | −0.631 | −0.359 | −0.189 | −0.442 |
| Full minus fixed height scale | +0.009 | +0.027 | −0.016 | +0.042 |
| G × Q conditional on learned height | +0.462 | +0.424 | +0.172 | +0.502 |

G × Q at H = 1 is RMSE(111) − RMSE(101) − RMSE(011) + RMSE(001). A positive value indicates that enabling one operation reduces the gain from the other. At 0 h the interaction ranged from 0.407 to 0.499 mm across the four layout averages. The original [factorial results](REVIEW_2019.md) average over both height settings. Configurations 010 and 100 have two diagonal fits only.

## Changes after removing training objectives

Each row subtracts the full objective and averages the two original settings and three layouts. The reference values were 9.357, 11.814, 7.177 and 10.585 mm, respectively.

| Terms removed | 0 h | Mean of 1–6 h | Pairs ≤25 km | Pairs ≤150 km |
| --- | ---: | ---: | ---: | ---: |
| Spatial increment | +0.066 | +0.022 | +0.031 | +0.043 |
| Composite score | +0.052 | +0.001 | +0.031 | +0.014 |
| Both | +0.094 | +0.020 | +0.045 | +0.047 |
| Reference auxiliary task | +0.059 | +0.025 | +0.029 | +0.030 |
| All three (point loss only) | +0.118 | +0.060 | +0.082 | +0.083 |
| Paired dependence terms only | +0.037 | +0.012 | +0.011 | +0.016 |

Removing the increment term alone increased the predicted-to-observed semivariance ratio within 25 km by 0.006 from 0.834. The local difference error rose at the same time. Recovering the magnitude of variation and predicting its sign and size at the right time are separate objectives.

## Reproduction and scope

Use [replicate_scores.py](replicate_scores.py) then [review_replication.py](review_replication.py) with the local fit outputs. [Station scores](replicate_dev.csv), [finite sums of squares](replicate_variation.csv), [loss contrasts](replicate_loss.csv), [layout scores](review_replication.csv) and [layout contrasts](review_replication_effects.csv) retain unrounded results. The pair calculation uses stations with at least 120 valid reports. The 25 km sample contains 41,041 valid pair records. Each pair error is the RMSE of a predicted difference minus its observed counterpart, pooled within a layout and fit. All estimates here use 2019 development observations. The [additional sites](evaluation_plan.json) have a separate scoring scheme.
