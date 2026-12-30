"""Constructive failure of uncentered pairing. Uses known laws, no fitting."""
import argparse

import pandas as pd

from theory_check import pair_cov, four_cells, DEST


def panel():
    rows = []
    for q in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
        cov = [pair_cov((36-a, 0), (q-a, 0)) for a in (18, -18)]
        cells = [four_cells(z) for z in cov]
        ex = cov[1][:, 0, 2].mean() - cov[0][:, 0, 2].mean()
        for law in ("G", "M"):
            dv = cells[0]["R11_"+law]-cells[1]["R11_"+law]
            rows.append([law, q, dv, ex, dv-ex, dv*(dv-ex) < 0])
    return pd.DataFrame(rows, columns="law query_km E_V E_X E_unadjusted wrong_choice".split())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    path = DEST/"asymmetry.csv"
    df = panel()
    if p.parse_args().write:
        df.to_csv(path, index=False, float_format="%.12g")
    pd.testing.assert_frame_equal(df, pd.read_csv(path), atol=1e-8, rtol=1e-8)
    print(df.to_string(index=False))
