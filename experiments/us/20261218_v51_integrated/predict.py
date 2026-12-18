"""Inference API for raw v4.8 forecasts. Does not require labels."""

from learn import Gate, t, np, pd, here, out, spatial, features_for, sha


def restore(arm, seed):
    path = out / f"{arm}_{seed}.pt"
    assert (
        sha(path)
        == pd.read_csv(here / "weights.csv")
        .set_index(["arm", "seed"])
        .loc[(arm, seed), "sha"]
    )
    model = Gate(arm)
    model.load_state_dict(t.load(path, weights_only=True))
    return model.eval()


@t.inference_mode()
def predict(
    model,
    prior,
    direct,
    localized,
    prior_sd,
    local_sd,
    history_hours,
    query,
    original,
    added,
):
    """Inputs [issue,site,7] in mm. Coordinates [site,3] are km, km, m."""
    p, d, l, u, v = [
        np.asarray(a, dtype=float)
        for a in (prior, direct, localized, prior_sd, local_sd)
    ]
    assert all(a.shape == p.shape and np.isfinite(a).all() for a in (p, d, l, u, v))
    assert p.ndim == 3 and p.shape[-2:] == (len(query), 7) and min(u.min(), v.min()) > 0
    assert 0 <= history_hours <= 336
    feats = [query[:, 2] / 2000, *spatial(query, original), *spatial(query, added)]
    x = features_for(d - p, l - p, u, v, history_hours, feats)
    mu, s, w = model(
        t.from_numpy(x),
        t.tensor(d - p, dtype=t.float32),
        t.tensor(l - p, dtype=t.float32),
    )
    return p + mu.numpy(), s.numpy(), w.numpy()


if __name__ == "__main__":
    from records import records, geometry, geo, layout

    # Translation equivariance: a common absolute offset cancels from all features.
    checked = 0
    for (a, b, h, seed, k), x, y, _ in records(False):
        if k != 20261210 or seed != 17:
            continue
        ids = layout(k, a)
        new = np.setdiff1d(layout(k, b), ids)
        q = geometry(geo["dev"])
        r, g = geometry(geo["train"][ids]), geometry(geo["train"][new])
        model = restore("no_geo", seed)
        d, l, e = np.moveaxis(y[:4], -1, 0)
        p = np.random.default_rng(9).uniform(10, 240, size=e.shape)
        u = x[:4, ..., 2] * 15
        v = x[:4, ..., 3] * 15
        m, s, w = predict(model, p, p + d, p + l, u, v, h, q, r, g)
        pred = np.load(out / f"{a}_{b}_{h}_{seed}_{k}_no_geo.npy")[:4]
        np.testing.assert_allclose(m - p + e, pred, atol=2e-5)
        assert np.all((w >= 0) & (w <= 1) & (s > 0))
        checked += 1
    assert checked == 12
    print("Verified", checked, "translation tests")
