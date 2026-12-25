# Rebuilding the NGL-only comparison

The four forecasts in this check use satellite-derived reference products from the Nevada Geodetic Laboratory (NGL). The reference-only refit estimates the seven-day nonlinear response and the slow regression from earlier NGL records. The primary study trained a separate model with CAS data. [Study definition](../../20261224_horizon90/replication_plan.json) · [Input catalogue](../../20261224_horizon90/input_ngl.csv) · [Station acknowledgements](../../20261224_horizon90/station_citations.csv)

The [replay receipt](receipt.json) covers 334,506 training examples, three neural networks, four prediction methods, two sets of target stations and four evaluation years. All 32 prediction arrays, including the seasonal fields, matched their archived SHA-256 digests. The largest absolute change in a double-precision normal-equation matrix was 1.67 × 10⁻¹⁶. An independent implementation recomputed 448 annual summaries and agreed with all 784 published values to eight decimal places. This is a computational replication on the original data.

## Run from the repository root

Use Python 3.11 or newer, NumPy, pandas, SciPy, requests and PyTorch. The receipt gives the tested training versions. The replay uses a new directory. Each stage verifies the preceding outputs. Obtain public station-year files from the [NGL archive](https://geodesy.unr.edu/gps_timeseries/IGS20/trop/) using the station and year in the input catalogue. Store the compressed files with status 200 under `<archives>/<role>/<station>.<year>.trop.zip` for roles prior, references, sealed and transfer. Each saved file is checked against the recorded size and SHA-256 before parsing. Later versions of a public archive may differ.

```powershell
$run = 'experiments/us/20261225_forecast_evidence/ngl_replay'
$raw = 'artifacts/ground_field_v2/horizon90/ngl'
$new = 'artifacts/independent_replay'
python -B "$run/inputs.py" references --work $new --archives $raw
python -B "$run/fit.py" --work $new --device cuda
python -B "$run/inputs.py" targets --work $new --archives $raw
python -B "$run/score.py" --work $new
```

The first two commands read reference observations and static station descriptors. The third command opens target archives after the 32 forecasts are recorded. The fourth command computes station and record weighted errors at 14 horizons or windows. Results are in `annual_scores.csv`, `means.csv` and `score.json`. The CPU option uses the same algorithm. Byte equality across devices, library versions and threading settings is not assumed.
