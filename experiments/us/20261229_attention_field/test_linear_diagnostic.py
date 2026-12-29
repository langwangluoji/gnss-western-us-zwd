import numpy as np
from linear_diagnostic import layout, operator, stats, metric, HOURS, NOISE, basis, LEADS, SCALES


def test_control():
    grid = layout(80,"even","snapshot")
    a, v = operator(grid)
    b, w = operator(grid,(0,))
    np.testing.assert_allclose(a[:,::7], b[:,::7], atol=1e-10)
    np.testing.assert_allclose(v[::7,::7], w[::7,::7], atol=1e-10)
    assert np.linalg.eigvalsh(v).min() > -1e-9


def test_static():
    grid = layout(81,"thin","contiguous")
    w, cov = operator(grid,(0,))
    risk = np.zeros_like(cov)
    for length in SCALES:
        y = basis(grid.xy,HOURS,length,0,0)[grid.mask]
        u = basis(grid.q,LEADS,length,0,0).reshape(8*7,-1)
        res = u-w.T@y
        risk += (res@res.T + NOISE**2*w.T@w)/len(SCALES)
    np.testing.assert_allclose(cov,risk,atol=1e-9)
    np.testing.assert_allclose(w[:,::7],w[:,6::7],atol=1e-10)


def test_moments():
    x = np.arange(16.).reshape(2,8)
    z = metric(x, True)
    np.testing.assert_array_equal(z,-np.ones((2,4)))
    np.testing.assert_array_equal(stats(z,0*z,z,2*z),[[1,1,1,0,1]]*2)
