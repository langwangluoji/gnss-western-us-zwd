# v2.4 development results

Selected architecture: hybrid

2019 development only: 180 origins, three layouts per density, two seeds. Test stations and 2020 remain locked.

| Density | Arm | h0 macro RMSE (mm) | F6 macro RMSE (mm) |
|---|---|---:|---:|
| 0.1 | latent | 11.3457 | 15.1290 |
| 0.1 | hybrid | 11.2078 | 15.0674 |
| 0.2 | latent | 10.5898 | 14.2986 |
| 0.2 | hybrid | 10.1899 | 14.1282 |
| 0.4 | latent | 10.0195 | 13.7528 |
| 0.4 | hybrid | 9.3116 | 13.4807 |

[Selection and intervals](selection.json) · [Probability comparison](probability_comparison.json)

The selected architecture is best under the registered acceptance rule among these two candidates, not a global optimum. Stage 2 has not run.
