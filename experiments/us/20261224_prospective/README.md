# A dated forecast with a twelve-day product gap

The [original issue](issue.json) of 24 December 2026 UTC contains 90 daily values for each of 341 locations in western North America, beginning on 25 December 2026 and ending on 24 March 2027. The 322 GNSS targets and 19 radiosonde locations will be assessed separately. The evaluation is pending. The [data inventory](daily_support.csv) records 133 valid GNSS reference stations on 12 December and none for the following 12 days in this snapshot. Exactly 18 of the last 30 days contained reference observations.

| Record | Role |
| --- | --- |
| [Primary issue](plan.json) | Original split, seasonal, harmonic and full GRU forecasts. The separate nominal issue uses 12 December as its reference day and includes dates already past when the snapshot was processed. |
| [Reporting-gap replay](delay_plan.json) | Retrospective stress test on the previously examined western stations. Suppress 12 days of data separately at each historical origin. |
| [Supplement](supplement.json) | Additional calendar forecast with data-age and fresh-day uncertainty at the same point. Both distributions use the earlier [2013–2016 calibration](../20261225_transfer90/distribution_plan.json). The original issue remains primary. |
| [Verification](verification_plan.json) | One spatial episode. Annual eligibility uses the origin year. Compare points over common observed days. Evaluate intervals on complete windows. |

## Historical stress test

With the 12-day gap, all recent hourly and same-day anomalies vanish. The first three days of the original split forecast therefore equal the harmonic background. The longer branch retains the observed portion of the past month. The [replay](delay_cutoff.csv) compares each masked implementation against direct recomputation from truncated records at 12 dates. It covers 77,760 numerical values.

| Endpoint | Seasonal RMSE | Split RMSE, full input | Split RMSE, gap | Original 90% coverage, full input | Original 90% coverage, gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Day 1 | 30.84 | 15.40 | 30.74 | 89.11% | 60.79% |
| Days 1–30 mean | 14.25 | 13.69 | 14.21 | 91.80% | 90.76% |
| Days 1–90 mean | 9.69 | 9.58 | 9.68 | 90.11% | 89.67% |

RMSE is in millimetres. [Annual results](delay_years.csv) and [equal-year means](delay_summary.csv) use 2022–2025 issues starting 14 January. This subset differs from the full [western study](../20261224_horizon90). All model coefficients are unchanged. For this sensitivity, interval scoring uses the common valid days at 80% support, unlike the complete-window probability assessment in the original study. The gap experiment informed the [secondary rule](../20261225_transfer90/age_plan.json) before any transfer observations were examined.

## Local audit

Use the repository root and the original product caches. Set the two adjacent experiment paths on the Python import path for a full test run. The numerical snapshots remain local in `artifacts/ground_field_v2/prospective`.

```powershell
$s = "experiments/us/20261224_prospective"
$env:PYTHONPATH = "$s;experiments/us/20261224_horizon90;experiments/us/20261225_transfer90"
python "$s/snapshot.py" audit
python "$s/supplement.py" audit
python "$s/verify_issue.py" audit
python -m pytest -q "$s"
```

[Original files](issue.json) and [additional files](age_issue.json) have separate hashes. The issue commands refuse to overwrite an existing forecast. The scoring command is manual. Run it once public archives cover the full period and the 25 March 2027 00 UTC sounding.

```powershell
python "$s/verify_issue.py" fetch-and-score --workers 3
```

This creates a timestamped verification directory. Score an existing snapshot with `local-score --snapshot <directory>`. Missing files are logged, and a panel with no observations on the last date remains pending. The tests compare historical NGL and radiosonde parsing with processed observations, check dates and exercise the scoring rules on constructed outcomes. The tests produce no estimates of future accuracy.
