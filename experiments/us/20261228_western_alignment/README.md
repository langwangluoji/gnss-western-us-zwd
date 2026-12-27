# Do station messages and query scoring shift the same spatial contrasts?

Across 148 western sites, the two fitted changes tended to point in similar directions. After subtracting the receiver mean at each issue, their pooled cosine was 0.592 at issue and 0.512 at six hours. Pairing changes from different fitted seeds gave 0.545 and 0.441. The jointly trained predictor also improved on a direct sum of the changes.

This is a [post hoc calculation](plan.json). The original western evaluation had already reported the [interaction in squared error](../20261225_field_learning/evidence/projection_effects.csv). We applied the [2019 decomposition](../20261227_message_overlap/plan.json) to the same frozen western predictions. Earlier work at other sites had examined these weather periods. The analysis compares fitted predictors at new locations and does not establish prospective performance or identify a unique physical mechanism.

## Spatial contrasts

| Quantity | At issue | Six hours |
|---|---:|---:|
| Interaction in MSE (mm²) | 12.118 [8.894, 16.172] | 11.677 [9.046, 14.672] |
| Twice the inner product (mm²) | 26.920 [22.144, 32.211] | 22.268 [18.998, 25.693] |
| Joint minus additive MSE (mm²) | −14.801 [−18.427, −11.472] | −10.591 [−12.862, −8.450] |
| Same-seed cosine | 0.592 [0.562, 0.617] | 0.512 [0.489, 0.532] |
| Crossed-seed cosine | 0.545 [0.513, 0.572] | 0.441 [0.416, 0.463] |

[All estimates](summary.csv) average over both height rules and seeds when the corresponding column says `both`. The pointwise 95% intervals use 4,096 paired draws from 48 blocks of 14 days, with the final block shortened. Each draw retains all sites, fitted predictors and switches together. The intervals describe variation over time conditional on the fitted models and observed network. Rounding can affect sums.

The original [field projection](../20261225_field_learning/spatial_projection_plan.json) required at least 120 records per receiver at each of seven leads. Within an issue, we kept receivers with all seven leads observed. All 2,676 issues had at least 12 receivers. The 261,880 complete receiver–issues span January 2025 through October 2026. Each issue receives equal weight and each available receiver receives equal weight within that issue. This differs from averaging receiver RMSEs.

## Reading the decomposition

The first two bits of a model name denote station messages (G) and the learned query score (Q). The last bit specifies the height rule (H). At fixed H and seed, write the prediction error as `eij` for switches `G=i` and `Q=j`. The table uses errors centred over receivers at each issue (`contrast`). The CSV also includes uncentred errors (`all`). Define `g = e10 − e00`, `q = e01 − e00` and `s = e00 + g + q`. Use the receiver average of each product as the inner product. Let L be the mean squared norm across issues, seeds and height rules.

```text
L(e11) − L(e10) − L(e01) + L(e00) = 2 E⟨g,q⟩ + L(e11) − L(s)
```

The positive inner product increases the error of simply adding the changes. At issue the joint model achieved 143.368 mm² against 158.169 mm² for the additive construction. This difference measures performance against that specific construction. The main interaction stays positive because the inner-product term is larger in magnitude.

The cosine divides the pooled inner product by the geometric mean of the two pooled energies. The crossed calculation pairs `g17` with `q42` and `g42` with `q17`, retaining each change’s own baseline. It removes reuse of one fitted baseline within a product. Training records, architecture, evaluation cases and potential systematic biases remain shared. Only same-seed products enter the identity.

[Calendar subsets](years.csv) hold full-period eligibility fixed. The centred crossed cosine at issue was 0.523 in 2025 and 0.564 in January–October 2026. At six hours the corresponding values were 0.421 and 0.460. These checks address direction only. The periods have different seasonal coverage.

## Reproduction

Run from the repository root with Python 3.11 or newer, NumPy and LF line endings. The public check uses synthetic vectors and released aggregates to verify support counts, the 16 prediction digests recorded in the [seal](../20261225_field_learning/evaluation_seal.json), 64 member MSEs, four original interactions and their interval endpoints, the decomposition identities and the year-to-panel arithmetic.

```sh
python -B experiments/us/20261228_western_alignment/verify.py
```

Full reproduction requires the previously released local cache. Set `ZWD_FIELD_CACHE` to its field directory or pass `--cache` with the directory path. The script validates the release marker, target archive and individual prediction bytes before computing the new intervals. Without `--write` it prints the pooled results without changing files.

```sh
python -B experiments/us/20261228_western_alignment/alignment.py --write
python -B experiments/us/20261228_western_alignment/verify.py
```

The outputs are [summary.csv](summary.csv), [years.csv](years.csv) and [checks.json](checks.json). The public tables suffice to check arithmetic. Re-estimating the new inner products and bootstrap intervals requires the archived predictions and the matched observation mask and errors.
