# When do more accurate station estimates improve a spatial difference?

This post hoc check uses frozen western predictions at previously scored stations. The [plan](plan.json) records which results were already known when each calculation was added. No fitting or scoring at another set of stations enters this analysis.

## Why compare differences?

At a fixed lead, subtract the mean error at each endpoint over the times shared by a receiver pair in one verification year and month. Keep at least six common times. For centered errors e_i and e_j the squared error of their difference is e_i² + e_j² − 2 e_i e_j. Pool pair records within the published distance bins. Define P and C as the graph 111 minus matched attention changes in the sum of endpoint error variances and twice their covariance. The change in increment MSE equals P − C. It is computed within each fit before averaging. An increment uses the simultaneous difference of two estimated vertical columns, in mm.

At issue, P and C were −16.284 and −16.548 mm² within 25 km. They almost cancel. At 150–300 km they were −16.426 and −8.484 mm². The corresponding difference errors changed by +0.264 and −7.942 mm². This accounting separates errors common to both sites from the differential error. It cannot distinguish instrumental noise from omitted weather.

The station message switch G and learned query score Q are a separate, within-architecture comparison. For each height rule and seed, take the four error increments a,b,c,d for (G,Q)=(0,0),(1,0),(0,1),(1,1). The two conditional gains are mean(a²−b²) and mean(c²−d²). Their difference is twice the mean product of g=b−a and q=c−a plus mean[d²−(b+c−a)²]. For the crossed cosine, take g and q from different seeds within the same height rule and pool products before normalization. Both height rules enter this analysis. The graph versus attention comparison uses the adaptive-height 111 fits only.

## Estimates and temporal uncertainty

[Results](scales.csv) use both seeds and the [same centered pairs](../20261228_spatial_increments/) at each lead. The pointwise 95% percentiles use 4096 paired resamples of 48 consecutive 14-day blocks (short final block). For delta_rmse we also take the 95th percentile of the largest absolute bootstrap deviation divided by the bootstrap standard deviation across the 16 comparisons. The interval within 25 km includes zero at both leads. The other 14 estimates favor the graph. These intervals condition on the available pairs, monthly centers, trained weights and network. The 25 km edge is a reporting convention.

In [checks](checks.json) we also omit one of the 41 endpoints in turn with all its incident edges. The point differences at issue range from 0.0155 to 0.0422 mm. These overlapping analyses do not represent independent networks. See the [matched-anchor comparison](../20261228_matched_triplets/) for a control for site and time composition, and the [station decomposition](../20261228_western_alignment/) for complete fields.

## Verification

From the repository root, use Python 3.11 or later with NumPy, SciPy and pandas.

- `python -B experiments/us/20261228_scale_interaction/verify.py` recomputes 208 estimates with their pointwise intervals and all 16 simultaneous intervals from [temporal block sums](blocks.csv). It checks the two identities, individual fit scores and synthetic examples. No private input is required.
- `python -B experiments/us/20261228_scale_interaction/scales.py` uses the original field archive in `ZWD_FIELD_CACHE`, validates the frozen files through both previous loaders and compares the recomputed outputs to the saved files. With `--write` it regenerates the three output files. The leave-one-site check requires local predictions.

Each block row contains the pair count n, sums for the two conditional gains (off, on), the inner product term (align), the joint correction, g², q², the crossed product, the two increment error sums of squares for each model (g17, g42, a17, a42), and sums for P and C. Intervals treat the weights and centering constants as fixed. An individual pair can share either endpoint with another pair.
