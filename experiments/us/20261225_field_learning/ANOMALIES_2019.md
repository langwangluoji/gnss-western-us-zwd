# Spatial contrasts within a calendar month

This diagnostic uses the archived 2019 development residuals and the same 180 issues, three layouts of 182 references and two fitted members. Only the scoring program reads the development observations. The method, target dates and model outputs remain fixed. No 150-site observations enter these results.

Take the difference between two sites at the same verification hour. Keep sites with at least 120 reports at the evaluated lead and pair–months with at least six common observations. Subtract each pair's monthly mean from its observed differences. Independently subtract the mean of the corresponding predictions over the same dates. All means are computed retrospectively. The raw comparison below uses exactly the same dates. Spatial differencing removes a common offset at an issue. Pair-specific monthly centring removes the monthly mean contrast, including any persistent terrain offset.

For an observed difference vector d and predicted mean differences m, the semivariance ratio is R = ∑m² / ∑d². Let c = ∑dm / √(∑d² ∑m²). The reduction in squared error relative to zero contrast is 1 − ∑(d−m)² / ∑d² = 2c√R − R. We check the identity before averaging each statistic over the six fits and layouts. The zero anomaly is a diagnostic reference, not an available forecast of the monthly baseline.

| Lead | Pair records within 25 km | Monthly mean removed | Observed semivariance (mm²) | Predicted semivariance (mm²) | Ratio | Squared-error reduction |
|---|---:|---|---:|---:|---:|---:|
|0 h|40,769|No|172.72|143.87|83.3%|85.2%|
|0 h|40,769|Yes|30.27|11.46|37.9%|34.0%|
|6 h|40,773|No|173.24|142.27|82.1%|83.2%|
|6 h|40,773|Yes|31.54|9.95|31.6%|26.7%|

The corresponding unfiltered analysis in [review_structure.csv](review_structure.csv) uses 41,041 records at 0 h. Large raw semivariance ratios include differences that persist across a month. Conditional means retain only part of the local fluctuation. The score can also reflect smoothing, representativeness and measurement error. It does not identify their separate contributions or the variance of a random draw from the model.

Run [review_anomalies.py](review_anomalies.py) from the repository root with the archived 2019 residuals. [Aggregate values](review_anomalies.csv) and [member results](review_anomaly_members.csv) include all eight distance groups, six models and both leads. These are descriptive checks on a shared development sample.
