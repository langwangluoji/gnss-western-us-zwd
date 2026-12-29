"""Verify the two-endpoint read and apply the separate fixed-expert gate trigger."""

import json
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import softplus
from motion import evidence
from pair_read import (
    pairs,
    training,
    truth,
    cases,
    moments,
    sources,
    terminal_gate,
    excess,
    DEST,
    WORK,
)
from world import conditional, draw, order, lock, write_json, sha, HERE

READS = ("rectangle", "pair")


def features(g, b):
    xy = torch.tensor(g.xy, dtype=torch.float64).expand(len(b.obs), -1, -1)
    x = torch.from_numpy(b.obs.astype(float))
    return torch.stack([score(x, xy)[:, 0] for score in (evidence, pairs)], dim=1)


def learn(seed):
    examples = []
    for g, b in training(seed):
        _, mp, mm, *_ = conditional(g, b.obs)
        examples.append(
            (
                features(g, b),
                torch.tensor(mp[:, :, 0]),
                torch.tensor(mm[:, :, 0]),
                torch.tensor(truth(b)),
            )
        )
    x, a, c, y = map(torch.cat, zip(*examples, strict=True))
    assert x.shape == (32000, 2, 3)
    w = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.02)
    perm = order(seed, len(x))
    for i in range(0, len(x), 32):
        idx = perm[i : i + 32]
        gate = torch.tanh((x[idx] * softplus(w)).sum(-1))
        mu = (a[idx] + c[idx])[:, None, :] * 0.5 + gate[..., None] * (a[idx] - c[idx])[
            :, None, :
        ] * 0.5
        # Independent rows of w have separate Adam moments and separate MSEs.
        loss = (mu - y[idx, None, :]).square().mean((0, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(w).all()
    return dict(zip(READS, softplus(w).detach().numpy().tolist(), strict=True))


def evaluated(weights):
    records = []
    audits = []
    for (k, geo, mask), g in cases(range(1000, 1024)):
        b = draw(g, [511249, k], 128)
        x = features(g, b).numpy()
        direct, rows = moments(g, b)
        np.testing.assert_allclose(x[:, 1], direct, atol=1.0e-11, rtol=1.0e-10)
        if mask == "staggered3":
            np.testing.assert_allclose(x[:, 0], 0, atol=1e-12)
        tags = dict(template=k, layout=geo, mask=mask)
        audits += [tags | r for r in rows]
        _, a, c, m, *_ = conditional(g, b.obs)
        a, c, m = [z[:, :, 0] for z in (a, c, m)]
        equal = excess(np.zeros(128), a, c, m)
        for j, name in enumerate(READS):
            for seed, coef in weights.items():
                gate = terminal_gate(x[:, j], np.array(coef[name]))
                value = excess(gate, a, c, m)
                records.append(
                    tags
                    | dict(
                        read=name,
                        seed=seed,
                        equal=equal,
                        regret=value,
                        brier=np.mean(((gate - b.sign) * 0.5) ** 2),
                        latent=excess(gate, a, c, truth(b)),
                    )
                )
    return pd.DataFrame(records), pd.DataFrame(audits)


def gate_run():
    torch.set_num_threads(1)
    src = sources("pair_gate.py")
    dest = DEST / "gate"
    if (dest / "manifest.json").exists():
        check_gate()
        return
    lock(WORK / "gate_lock.json", src)
    weights = {s: learn(s) for s in (17, 42)}
    print(weights, flush=True)
    u, c = evaluated(weights)
    assert len(u) == 1152 and len(c) == 864
    z = (
        u.groupby(["seed", "read", "mask"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="template")
    )
    z["recovery"] = 1 - z.regret / z.equal
    mark = z[z["mask"] == "staggered3"]
    np.testing.assert_allclose(
        mark[mark["read"] == "rectangle"].recovery, 0, atol=1e-10
    )
    approved = bool((mark[mark["read"] == "pair"].recovery >= 0.1).all())
    print(z.round(5).to_string(index=False))
    dest.mkdir(parents=True, exist_ok=True)
    tables = {}
    for f, t in (("units.csv", u), ("summary.csv", z), ("moments.csv", c)):
        t.to_csv(dest / f, index=False, float_format="%.15g", lineterminator="\n")
        tables[f] = sha(dest / f)
    write_json(
        dest / "manifest.json",
        dict(
            sources=src,
            tables=tables,
            weights=weights,
            seeds=[17, 42],
            updates_per_fit=1000,
            parameters=3,
            trigger=approved,
            scope="Two read rules trained only with correct opposing experts. Fresh synthetic templates 1000..1023. Scores are squared losses at issue time. No GNSS labels or full networks.",
        ),
    )
    print("Proceed to paired synthetic fits:", approved)


def check_gate():
    dest = DEST / "gate"
    result = json.loads((dest / "manifest.json").read_bytes())
    assert sources("pair_gate.py") == result["sources"]
    assert all(sha(dest / k) == v for k, v in result["tables"].items())
    scores = pd.read_csv(dest / "units.csv")
    part = scores.query("mask=='staggered3' and read=='pair'")
    assert len(part) == 96
    g = part.groupby("seed")[["equal", "regret"]].mean()
    assert list(g.index) == [17, 42]
    if result["trigger"] != bool((1 - g.regret / g.equal >= 0.1).all()):
        raise ValueError("Inconsistent trigger")
    if not result["trigger"]:
        raise RuntimeError(
            "Fixed-expert stage did not qualify the paired synthetic training"
        )
    return sha(HERE / "pair_read_results/gate/manifest.json")


if __name__ == "__main__":
    gate_run()
