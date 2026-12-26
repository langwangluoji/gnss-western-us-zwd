"""Numerical checks for the paired, within-month development score."""
import numpy as np
import pandas as pd
from domain import HERE
from review_anomalies import energies, summary


def test_paired_time_mask_and_count():
    rng = np.random.default_rng(119)
    y = rng.normal(size=(12, 4))
    m = y*0.7 + rng.normal(size=y.shape)
    for i, stop in enumerate([5,6,10,12]):
        y[stop:,i] = m[stop:,i] = np.nan
    n, groups, values = energies(y,m)
    assert n == 28 and groups == 3
    expected = np.zeros((2,4))
    for a,b in zip(y.T[1:],m.T[1:]):
        ok = np.isfinite(a)
        a,b = a[ok],b[ok]
        for j in range(2):
            expected[j] += [a@a,b@b,a@b,(a-b)@(a-b)]
            a,b = a-a.mean(),b-b.mean()
    np.testing.assert_allclose(values,expected)


def test_offsets_reversal_and_skill():
    y = np.arange(24).reshape(8,3).astype(float)
    m = y/2
    n,_,v = energies(y,m)
    w = energies(-(y+[4,5,6]),-(m+[2,9,7]))[-1]
    np.testing.assert_allclose(v[1],w[1])
    result = summary(n,v[1])
    np.testing.assert_allclose([result["amplitude_ratio"],result["alignment"],result["skill"]],[0.25,1,0.75])
    np.testing.assert_allclose(summary(n,energies(y,y)[-1][1])["skill"],1)
    np.testing.assert_allclose(summary(n,energies(y,0*y)[-1][1])["skill"],0)


def test_member_identity_and_masks():
    a = pd.read_csv(HERE/"review_anomaly_members.csv", dtype={"model":str})
    assert len(a) == 6*6*2*8*2
    np.testing.assert_allclose(a.skill,1-a.rmse**2/(2*a.observed),atol=1e-9)
    np.testing.assert_allclose(a.skill,2*a.alignment*np.sqrt(a.amplitude_ratio)-a.amplitude_ratio,atol=1e-9)
    assert (a.groupby(["lead","hi_km"]).records.nunique()==1).all()
    s = a[(a.lead==0)&(a.hi_km==25)]
    assert (s.records==40769).all() and (s.pair_months==2878).all()
    assert s.query('scale == "centred"').observed.max()<s.query('scale == "raw"').observed.min()
