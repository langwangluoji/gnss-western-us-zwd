"""Compare temporal dependence with exactly matched 199-member daily marginals."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from compare import windows
from daily import HERE, sha
from dependence import FILE, LAGS, ranked
from probability import read, values
from resampling import REPS, SEED, draw_blocks, station_stat, year_samples
from spec import BANDS, Case, YEARS
from verification import Panel, ENDPOINTS, VERIFY, save_table

FOCUS = ("D1-30", "D1-90", "D31-90")
EPS = ["energy", "variogram"] + [
    f"{a}_{k}" for a in FOCUS for k in ["crps", "cover90", "width90", "is90"]
]


def ensemble_scores(x, y):
    """B forecasts, M members, H days. All scores refer to an empirical measure."""
    assert x.shape[1:] == (199, 90) and y.shape == (len(x), 90)
    # Center on the verifying path to improve FP32 relative accuracy of pairwise norms.
    z = x - y.unsqueeze(1)
    dist = torch.cdist(z, z, p=2, compute_mode="use_mm_for_euclid_dist")
    dist.diagonal(dim1=-1, dim2=-2).zero_()
    energy = (z.norm(dim=-1).mean(1) - 0.5 * dist.mean((1, 2))) / np.sqrt(x.shape[-1])
    v = []
    for lag in LAGS:
        obs = (y[:, lag:] - y[:, :-lag]).abs().sqrt()
        member = (x[..., lag:] - x[..., :-lag]).abs().sqrt().mean(1)
        v.append((obs - member).square().mean(-1))
    ans = [energy, torch.stack(v).mean(0)]
    coef = torch.arange(-198, 199, 2, device=x.device, dtype=x.dtype) / (199**2)
    for name in FOCUS:
        a, b = BANDS[name]
        u = x[..., a - 1 : b].mean(-1).sort(1).values
        t = y[:, a - 1 : b].mean(-1)
        crps = (u - t[:, None]).abs().mean(1) - u @ coef
        low, high = u[:, 9], u[:, 189]
        cover = ((t >= low) & (t <= high)).to(x.dtype)
        width = high - low
        score = width + 20 * ((low - t).clamp_min(0) + (t - high).clamp_min(0))
        ans += [crps, cover, width, score]
    return torch.stack(ans, 1)


def direct_scores(mu, s, y, law):
    rows = []
    for k in FOCUS:
        a, b = BANDS[k]
        center, scale, target = [
            v[:, a - 1 : b].mean(-1, dtype="f8") for v in (mu, s, y)
        ]
        z = values(law, k, center, scale, target, "empirical")
        rows.extend([z[w] for w in ["crps", "cover90", "width90", "is90"]])
    return np.column_stack(rows)


def averaged(values, mask):
    m = mask.sum(0)
    jj = np.nonzero(mask)[1]
    use = m > 0
    assert len(values) == len(jj) and np.isfinite(values).all()
    b = np.zeros((mask.shape[1], values.shape[1]), dtype=float)
    np.add.at(b, jj, values)
    return (b[use] / m[use, None]).mean(0)


@torch.inference_mode()
def measure(mu, s, y, ranks, law, device="cpu", batch=96):
    grid = {
        k: torch.as_tensor(ranked(index, law), device=device, dtype=torch.float32)
        for k, index in ranks.items()
    }
    parts = {k: [] for k in ranks}
    for i in range(0, len(mu), batch):
        x, sd, valid = [
            torch.as_tensor(z[i : i + batch], device=device, dtype=torch.float32)
            for z in (mu, s, y)
        ]
        check = None
        for k, delta in grid.items():
            wide = (x[:, None, :] + sd[:, None, :] * delta).clamp_min(0.0)
            if i == 0:
                test = wide.sort(1).values
                if check is not None:
                    assert torch.equal(test, check)
                else:
                    check = test
            score = ensemble_scores(wide, valid)
            if i == 0:
                # Verify on two examples in double precision, independently of device.
                z = ensemble_scores(wide[:2].cpu().double(), valid[:2].cpu().double())
                torch.testing.assert_close(
                    score[:2].cpu().double(), z, rtol=2.0e-4, atol=8.0e-4
                )
            parts[k].append(score.cpu().numpy())
    return {k: np.concatenate(v).astype("f8") for k, v in parts.items()}


def score(p, ranks, law, device):
    mask = p.keep(mode="complete")[..., ENDPOINTS.index("D1-90")]
    assert mask.any()
    params = p.pred("split")[mask], windows(p.scale)[mask], p.yday[mask]
    assert all(np.isfinite(v).all() for v in params)
    tab = measure(*params, ranks, law, device)
    rows = []
    common = dict(
        region=p.case.name,
        year=p.year,
        sites=int(mask.any(0).sum()),
        paths=int(mask.sum()),
    )

    def append(mode, seed, mat, names):
        stats = averaged(mat, mask)
        rows.append(dict(**common, template=mode, seed=seed, **dict(zip(names, stats))))

    for label, value in tab.items():
        k, _, seed = label.partition("_")
        append(k, int(seed or 0), value, EPS)
    append("direct_window", 0, direct_scores(*params, law), EPS[2:])

    def average_of(name):
        return np.mean(
            [v for label, v in tab.items() if label.startswith(name)], axis=0
        )

    delta = average_of("shuffled") - average_of("historical")
    a = np.zeros((*mask.shape, len(EPS)))
    a[mask] = delta
    valid = np.broadcast_to(mask[..., None], a.shape)
    w = draw_blocks(p.n, 90, REPS, np.random.default_rng(SEED + p.year * 1000 + 90))
    draws = station_stat(a, valid, w, root=False)
    point = averaged(delta, mask)
    return rows, point, draws


def main(device):
    from freeze import require_seal

    require_seal()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    process = json.loads((HERE / "dependence_fit.json").read_bytes())
    assert sha(FILE) == process["sha256"]
    with np.load(FILE) as d:
        ranks = dict(d)
    law = read("split")
    start = time.monotonic()
    detail, ci = [], []
    for region in ["original", "additional"]:
        means, raw = [], []
        for year in YEARS:
            p = Panel(Case(region, year))
            rows, point, draws = score(p, ranks, law, device)
            detail.extend(rows)
            means.append(point)
            raw.append(draws)
            print(
                region,
                year,
                rows[0]["paths"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        means = np.stack(means)
        draws = year_samples(means, np.stack(raw), SEED + 90)["combined"]
        lo, hi = np.nanquantile(draws, [0.025, 0.975], axis=0)
        for j, name in enumerate(EPS):
            ci.append(
                dict(
                    region=region,
                    contrast="shuffled_minus_historical",
                    metric=name,
                    difference=means[:, j].mean(),
                    lower=lo[j],
                    upper=hi[j],
                    years_positive=int((means[:, j] > 0).sum()),
                    valid_replicates=np.isfinite(draws[:, j]).sum(),
                )
            )
    tab = pd.DataFrame(detail)
    save_table(tab, "dependence_templates", VERIFY)
    yearly = (
        tab.groupby(["region", "year", "template"])[["paths", "sites", *EPS]]
        .mean()
        .reset_index()
    )
    summary = yearly.groupby(["region", "template"])[EPS].mean()
    summary["years"] = yearly.groupby(["region", "template"]).year.nunique()
    summary["n"] = yearly.groupby(["region", "template"]).paths.sum().astype(int)
    summary["site_years"] = (
        yearly.groupby(["region", "template"]).sites.sum().astype(int)
    )
    save_table(yearly, "dependence_years")
    save_table(summary.reset_index(), "dependence")
    save_table(pd.DataFrame(ci), "dependence_gain")
    save_table(
        tab.groupby(["region", "template", "seed"])[EPS].mean().reset_index(),
        "dependence_seeds",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    main(ap.parse_args().device)
