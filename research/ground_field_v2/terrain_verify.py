"""G0 data and model checks executed before the paired screen."""

import numpy as np
import pandas as pd
import torch
import rasterio
from terrain_cache import RUN, ROOT, DATA, SPEC, checksum, describe, patch, profile
from gnss_field.ground_field.terrain import TerrainGraph


@torch.no_grad()
def verify(blocks, patches, edges):
    from terrain_screen import select

    assert checksum(ROOT / "dem_v1/west_srtm_3s.tif") == SPEC["dem_sha256"]
    assert np.isfinite(edges).all() and np.isfinite(patches).all()
    flat = np.ones(33) * 500
    assert describe(flat, 3, -32768)[0] == 0
    flat[8] = 900
    a = describe(flat, 3, -32768)
    b = describe(flat[::-1], 3, -32768)
    assert a[0] == 0.4 and b[0] == 0.4 and a[3] == -b[3] and a[-1] == 0.1
    assert describe(np.full(33, -32768.0), 3, -32768).sum() == 0
    geo = np.load(DATA / "geometry.npz")
    tab = pd.read_csv(
        DATA / "split.csv", dtype={"station": str}, keep_default_na=False
    ).set_index("station")
    tab = tab.loc[np.r_[geo["train_ids"], geo["dev_ids"]]]
    g0 = np.vstack([geo["train"], geo["dev"]])
    with rasterio.open(ROOT / "dem_v1/west_srtm_3s.tif") as src:
        arr = src.read(1)
        coords = np.stack(
            (~src.transform) * (tab.lon.to_numpy(), tab.lat.to_numpy()), 1
        )
        for k in (0, 6):
            ids = np.load(RUN / f"ids{k}.npz")
            for a, b in zip(ids["c"][:8], ids["q"][:8]):
                km = np.linalg.norm(g0[a, :2] - g0[b, :2]) * 1000
                v = profile(arr, coords, a, b, km, src.nodata)
                np.testing.assert_allclose(v, edges[b, a], atol=1e-5)
                x, y = coords[a].astype(int)
                np.testing.assert_allclose(
                    patch(arr, x, y, tab.iloc[a].lat, src.nodata), patches[a]
                )
    x, y, g, q, e, t, *_ = blocks[0]
    x, t = x[:2], t[:2]
    h = torch.tensor([0, 6], device="cuda")
    torch.manual_seed(17)
    net = TerrainGraph(SPEC["arms"]["A"]).cuda().eval()
    ref = net(x, g, q, e, t, h)
    s = torch.randperm(len(g), device="cuda")
    u = torch.tensor([2, 0, 2, 5], device="cuda")
    sub = net(x[:, s], g[s], q[u], select(e, s, u), t, h)
    torch.testing.assert_close(sub, ref[:, u], rtol=0, atol=1e-5)
    assert net(x * 0, g, q, e, t, h).isfinite().all()
    assert torch.equal(ref, net(torch.cat([x, torch.randn_like(x)], 2), g, q, e, t, h))
    for name, opts in SPEC["arms"].items():
        m = TerrainGraph(opts).cuda()
        assert m(x, g, q, e, t, h).isfinite().all(), name
    base = TerrainGraph(SPEC["arms"]["T"]).cuda()
    base.load_state_dict(net.state_dict())
    for module in [net.path_bias, net.axis_bias, net.embed]:
        for v in module.parameters():
            v.zero_()
    torch.testing.assert_close(
        net(x, g, q, e, t, h), base(x, g, q, e, t, h), rtol=0, atol=1e-5
    )
    print("G0 geometry and model checks passed", flush=True)
