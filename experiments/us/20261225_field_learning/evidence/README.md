# Frozen western new-site evaluation

The [source revision](https://github.com/langwangluoji/gnss-western-us-zwd/commit/b797c2eaa7ded7024256d938ba548ed99a25fc8f) preceded the [standalone commitment](https://github.com/langwangluoji/gnss-western-us-zwd/commit/85d3253d7ea590874bc16bb170a2443b51938d37). [release.json](release.json) links the verification records to the manifest. This comparison tests additional locations in the original western window, during weather periods examined at other sites. The fitting and scoring archives use different products. The comparison combines location, period and product changes.

## How to check

Use Python 3.11 or later and LF line endings. Run `python -B experiments/us/20261225_field_learning/evidence/verify_public.py` from the repository root. This checks aggregate file digests, counts, the six main differences, their published interval arithmetic and the conditional message effects. Full re-estimation of the bootstrap distribution needs the local predictions and records. The [protocol](../evaluation_plan.json), [scoring implementation](../holdout.py), [independent parser](../audit_record.py) and [numerical checks](checks.json) describe that process.

The issue schedule covered 2,676 times from January 2025 through October 2026. All 150 selected locations provided some data. At each lead, 148 had at least 120 records. At issue, 264,853 of 265,048 valid pairs entered the station score. The separate parser agreed on the masks and all 1,855,460 valid entries across the seven leads. The mean model uses 182 scheduled reference codes with variable reporting. No target history was supplied.

## Station-macro RMSE in millimetres

| Estimator | At issue | Average of six hourly RMSEs | At 6 h |
| --- | ---: | ---: | ---: |
| Full graph, 26k | 10.729 | 12.503 | 14.135 |
| Matched attention | 11.124 | 12.759 | 14.386 |
| Adapted Graph WaveNet | 12.906 | 14.600 | 16.295 |
| Height-adjusted kriging held fixed | 12.673 | 14.778 | 17.000 |

[Means](means.csv) · [Coverage](coverage.csv) · [Time and site sensitivities](mean_robustness.csv) · [Paired intervals](mean_ci.csv) · [Block sensitivity](block_sensitivity.csv)

| Prespecified effect at issue | Difference | Simultaneous 95% interval |
| --- | ---: | ---: |
| Graph minus kriging | −1.944 | [−2.790, −1.097] |
| Graph minus Wave | −2.177 | [−2.980, −1.374] |
| Graph minus attention | −0.395 | [−0.612, −0.178] |
| Station messages | −0.282 | [−0.415, −0.148] |
| Query score | −1.042 | [−1.468, −0.617] |
| Learned height scale | +0.035 | [−0.062, +0.131] |

Each switch effect averages the on-minus-off contrast over the remaining switches. Estimates average the original two fitted scores. Intervals use 4,096 paired draws over 14-day blocks and 200 km squares. At issue the full graph ranked seventh in the 56-estimator catalogue. The point difference relative to the lowest entry (the zero-displacement fit) was +0.026 mm, with a pointwise interval [−0.024, +0.077]. The original comparison roster remains fixed.

## Mechanisms and support

- [Station messages](mean_ci.csv) reduced RMSE by 0.531 mm without query scoring and by 0.032 mm with it. The interaction was +0.500 mm [0.322, 0.714] with a pointwise interval. The original [2019 diagnostic](../REVIEW_2019.md) and [finite crossed fits](replicate_variation.csv) use different training panels. [Key interventions](route_ci.csv) and [loss ablations](loss_scores.csv) have separate simultaneous families.
- [Sector transfer](sector_transfer_ci.csv) changes training and observing regions separately. On 669 issues with matched reporting masks, switching only the training sector increased error by 0.309 mm [−0.016, 0.635]. Switching only the observing sector increased error by 21.238 mm [15.740, 26.736]. These are simultaneous intervals for the absolute-coordinate model within the sector family. [Thinning](thinning_scores.csv) and [removing individual reporters](removal_ci.csv) use their own schedules. The latter uses the 40k graph.
- [Raw differences](increments.csv) within 25 km gave observed and reconstructed correlations of 0.987 and 0.994 at issue. The estimated means retained 45.5% of the observed semivariance. The [projection](projection_effects.csv) attributes 8.296 of the 10.098 mm² improvement over attention to spatial contrasts.
- [Joint scores](field.csv) use a separate 40k mean. Keeping each site trajectory distribution fixed, nominal 90% intervals for the reporting-site mean covered 35.9% at six hours for independent sites, 99.5% for neural factors and 89.5% for the fitted kernel mixture. Its coverage at issue was 72.0%. Consult [marginal scores](marginal_ci.csv), [increment moments](moment_ci.csv) and [joint intervals](field_ci.csv) for the different estimands.

The [daily analysis](../daily_evidence/) and radiosonde comparisons concern separate observations and sampling units. They do not enter the hourly ranking.
