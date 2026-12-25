"""Include later, reference-only calibration controls as a separate analysis.

All original prediction counts, primary estimands, intervals and release steps
remain unchanged. This addition is included in the same pre-outcome manifest.
"""

import sys

from domain import HERE, digest, ROOT


def evidence(inventory=False):
    root = HERE / "regional"
    files = ("native_index.csv", "forecast_record.json", "layers_index_western.csv")
    if inventory and not all((root / k).is_file() for k in files):
        return {"pending": [k for k in files if not (root / k).is_file()]}
    sys.path.insert(0, str(root))
    from regional_seal import audit

    return audit(west=True)


def run(sample, y, folder, manifest):
    files = manifest["fixed"]["regional"]["programs"]
    assert all(digest(ROOT / k) == v for k, v in files.items())
    assert manifest["fixed"]["regional"] == evidence()
    from transfer_metrics import western

    western(sample, y, folder)
