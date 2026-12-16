from observations import read_history, station_history

"""Evaluate marginals and paired distributions without changing the means."""

from run import orig, layouts, sp, z, gd, g, d, past, future, hours, gpu
from dynamics import temporal, copula
import numpy as np
import torch as t
import math, csv
from pathlib import Path


def nll(x, s):
    return 0.5 * (x / s) ** 2 + s.log() + 0.5 * math.log(2 * math.pi)


def crps(x, s):
    a = x / s
    return x * t.erf(a / math.sqrt(2)) + s * (
        math.sqrt(2 / math.pi) * (-0.5 * a * a).exp() - 1 / math.sqrt(math.pi)
    )


def pair(x, y, s, u, r):
    a, b = x / s, y / u
    var = (s * s + u * u - 2 * r * s * u).clamp_min(1e-5)
    radius = (a * a + b * b - 2 * r * a * b) / (1 - r * r)
    return t.stack(
        [
            nll(x, s) + nll(y, u) + copula(a, b, r),
            crps(y - x, var.sqrt()),
            ((y - x).abs() <= 1.644854 * var.sqrt()).float(),
            (radius <= 5.991465).float(),
            math.pi * 5.991465 * s * u * (1 - r * r).sqrt(),
        ],
        -1,
    )


@t.no_grad()
def assess(net, folder):
    dist = (d[:, None, :2] - d[None, :, :2]).norm(dim=-1) * 1000
    ix, jx = t.where(t.triu((dist > 0) & (dist <= 150), diagonal=1))
    assert len(ix) > 0
    src, dst = t.cat([ix, jx]), t.cat([jx, ix])
    rows = []
    errors = []
    for name in layouts:
        ids = gpu(sp["layouts"][name])
        parts = []
        totals = {}

        def add(k, vals, mask):
            a = (
                vals.masked_fill(~mask[..., None], 0)
                .reshape(len(vals), -1, vals.shape[-1])
                .double()
                .sum(1)
            )
            totals.setdefault(k, []).append(
                t.cat([a, mask.reshape(len(vals), -1).sum(1, keepdim=True)], 1)
            )

        for h in gpu(orig).split(6):
            pos = h[:, None, None] - int(hours[0])
            x = read_history(pos, ids[:, None])
            y = gd[pos + future].transpose(1, 3).squeeze(3)
            p, _, (s, r, f) = net(
                x,
                g[ids].expand(len(h), -1, -1),
                d.expand(len(h), -1, -1),
                t.ones_like(x[:, :, 0], dtype=t.bool),
                h,
                station_history(gd, pos, gpu(np.arange(len(d)))[:, None]),
                "",
            )
            e = p * 45 + 80 - y
            parts.append(e)
            m = e.isfinite()
            for j in (0, 6):
                a, u = e[..., j], s[..., j]
                add(
                    "marginal" + str(j),
                    t.stack(
                        [
                            nll(a, u),
                            crps(a, u),
                            (a.abs() < 1.644854 * u).float(),
                            3.289708 * u,
                            t.zeros_like(u),
                        ],
                        -1,
                    ),
                    m[..., j],
                )
            corr = temporal(r, f, 6).squeeze(-1)
            space = (f[:, ix, 6] * f[:, jx, 6]).sum(-1)
            for tag, c in [("full", 1.0), ("independent", 0.0)]:
                cross = (f[:, src, 0] * f[:, dst, 6]).sum(-1)
                add(
                    "cross_" + tag,
                    pair(
                        e[:, src, 0],
                        e[:, dst, 6],
                        s[:, src, 0],
                        s[:, dst, 6],
                        cross * c,
                    ),
                    m[:, src, 0] & m[:, dst, 6],
                )
                add(
                    "time_" + tag,
                    pair(e[..., 0], e[..., 6], s[..., 0], s[..., 6], corr * c),
                    m[..., 0] & m[..., 6],
                )
                add(
                    "space_" + tag,
                    pair(e[:, ix, 6], e[:, jx, 6], s[:, ix, 6], s[:, jx, 6], space * c),
                    m[:, ix, 6] & m[:, jx, 6],
                )
        errors.append(t.cat(parts).cpu().numpy())
        for key, vs in totals.items():
            for i, row in enumerate(t.cat(vs).cpu().numpy()):
                rows.append([name, i, key, *row])
    with (folder / "by_origin.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "layout origin metric nll crps coverage90 ellipse95_or_width area count".split()
        )
        w.writerows(rows)
    return np.stack(errors)
