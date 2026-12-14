"""Generate and validate local paired training schedules without submitting jobs."""

from research.ground_field_v2.v31_terrain import *
import hashlib, json


def schedule():
    rng = np.random.default_rng(314159)
    ids = np.array(split["fit"])
    assert not np.intersect1d(ids, cal).size
    by_group = [ids[groups[ids] == v] for v in np.unique(groups[ids])]
    dates = hours.astype("datetime64[h]")
    months = dates.astype("datetime64[M]").astype(int) % 12
    pick = np.arange(
        719,
        np.searchsorted(hours, int(np.datetime64("2019-01-01", "h").astype(int))) - 6,
    )
    origins = np.sort(
        np.concatenate(
            [rng.choice(pick[months[pick] == m], 30, False) for m in range(12)]
        )
    )
    assert len(np.unique(origins)) == 360 and hours[origins[-1]] + 6 < int(
        np.datetime64("2019-01-01", "h").astype(int)
    )
    rows = []
    bundle = {"origins": hours[origins]}
    for n in range(6):
        ordered = rng.permutation([rng.choice(idx) for idx in by_group])
        q = ordered[363:]
        for count in [91, 182, 363]:
            c = ordered[:count]
            assert not np.intersect1d(groups[c], groups[q]).size
            bundle[f"c_{n}_{count}"] = c
            bundle[f"q_{n}"] = q
            i, j, d = pairs(geo["train"][q], 10)
            mid = np.floor((geo["train"][q[i], :2] + geo["train"][q[j], :2]) * 5)
            rows.append(
                dict(
                    layout=n,
                    n_input=count,
                    n_query=len(q),
                    pairs10=len(i),
                    groups10=len(np.unique(mid, axis=0)),
                )
            )
    np.savez(cache / "formal_design.npz", **bundle)
    pd.DataFrame(rows).to_csv(dest / "schedule.csv", index=False)
    return hashlib.sha256(
        b"".join(np.asarray(v, dtype="<i8").tobytes() for v in bundle.values())
    ).hexdigest()


def check():
    ks = primary[:1]
    p = pack(ks, dg, td[:2])
    audit = {"schedule_sha256": schedule()}
    for arm in [*range(11), 14]:
        net = Head(arm).cuda().eval()
        net.load_state_dict(
            torch.load(cache / f"terrain_17_{arm}.pt", weights_only=True)
        )
        q = torch.arange(len(dg), device="cuda")

        def run(q, p):
            z = torch.zeros_like(q)
            return net(p, (z, z, q, z + 6))

        a, l, f = run(q, p)
        perm = torch.tensor([3, 1, 3, 0], device=device)
        for ref, got in zip((a, l, f), run(perm, p)):
            torch.testing.assert_close(ref[perm], got, atol=2e-5, rtol=1e-5)
        missing = (*p[:2], torch.full_like(p[2], float("nan")), p[3])
        assert all(v.isfinite().all() for v in run(perm, missing))
        d = tensor(cdist(dg[:, :2], dg[:, :2]) * 1000)
        K = kernel(
            d.flatten(),
            f[:, None].expand_as(d).flatten(),
            f[None, :].expand_as(d).flatten(),
        ).view(len(q), len(q), 4)
        cov = (K * a[:, None, :4] * a[None, :, :4]).sum(-1) + torch.diag(a[:, 4] ** 2)
        torch.testing.assert_close(cov, cov.T, atol=0.001, rtol=1e-5)
        torch.testing.assert_close(cov.diag(), a.square().sum(1))
        torch.linalg.cholesky(cov)
        audit[str(arm)] = float(torch.linalg.eigvalsh(cov.double()).min())
    (dest / "checks.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    with torch.inference_mode():
        check()


def smoke():
    import time
    from gnss_field.ground_field.v3 import GraphDataset, StationGraphField

    a = cfg["normalization"]
    ds = GraphDataset(
        data,
        split["fit"],
        a["mean"][:1],
        a["std"][:1],
        device="cuda",
        calibration=cal,
        paired_layout=True,
    )
    bundle = np.load(cache / "formal_design.npz")
    rows = []
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(folder(seed) / "best.pt", map_location="cpu", weights_only=True)
        )
        for n in range(6):
            for count in (91, 182, 363):
                c = bundle[f"c_{n}_{count}"]
                q = bundle[f"q_{n}"]
                layouts["smoke"] = c
                t = bundle["origins"][[0, -1]]
                batch = pack(["smoke"], geo["train"][q], t)
                del layouts["smoke"]
                net2 = Head(6).cuda().eval()
                net2.load_state_dict(
                    torch.load(cache / f"terrain_{seed}_6.pt", weights_only=True)
                )
                assert np.isfinite(infer(net2, batch, (1, 2, len(q), 7))).all()
                for issue in t:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    obs, req, y, m = ds.batch(int(issue), c, q, "train")
                    p = net(obs, req)
                    assert (
                        torch.isfinite(p.mean).all()
                        and m.any()
                        and p.mean.shape == y.shape
                    )
                    torch.cuda.synchronize()
                    rows.append(
                        dict(
                            seed=seed,
                            layout=n,
                            n_input=count,
                            issue=issue,
                            valid=int(m.sum()),
                            seconds=time.perf_counter() - start,
                        )
                    )
    pd.DataFrame(rows).to_csv(dest / "smoke.csv", index=False)
    print(len(rows))


if __name__ == "__main__":
    with torch.inference_mode():
        smoke()
