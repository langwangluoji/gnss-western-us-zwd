"""Analytical trajectory and direction controls independent of performance."""

from model import *
from make import positions

q = np.array([[25.0, -51.0, 400.0]])
pos = positions(q)[0]
assert np.allclose(pos[6, 1], [-215, -51])
assert np.allclose(pos[6, 5], [265, -51])
idx = routes("ray").numpy()
for alt in ["twist", "reverse", "turn"]:
    np.testing.assert_array_equal(
        np.sort(idx, axis=1), np.sort(routes(alt).numpy(), axis=1)
    )
# A synthetic eastward pattern exactly follows the eastbound characteristic.
# Sample its distance from the wave centre at each lag for a forecast due at h=6.
offset = np.arange(3) * 3
dist = np.linalg.norm(
    pos[:, :, None, :] - (q[0, :2] - (6 + offset[:, None]) * vel[1]), axis=-1
)
mismatch = dist.ravel()[idx[6]].mean(-1)
assert mismatch.argmin() == 1 and mismatch[1] < 1e-6
assert dist.ravel()[routes("reverse").numpy()[6, 1]].mean() > 500
# Attention is normalized over directions for each lead.
t.manual_seed(17)
grid = t.randn(4, 13, 9, 3, 5)
base = t.randn(4, 2, 14)
assert Query("ray").read[-1].out_features == 2
with t.no_grad():
    net = Query("ray")
    mu, s, a = net(grid, base)
    t.testing.assert_close(a.sum(-1), t.ones_like(mu))
    assert t.isfinite(mu).all()
    # All h=0 paths terminate at the query, older locations differ.
    assert (idx[0, :, 0] < 27).all() and idx[0, 1, 2] >= 6 * 27
    print("trainable parameters", sum(p.numel() for p in net.parameters()))
print("eastward test", mismatch.round(1))
