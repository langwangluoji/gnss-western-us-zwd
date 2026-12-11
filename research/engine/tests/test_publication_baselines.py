import numpy as np
import pytest


def test_kriging_observation_covariance_and_constant():
    from research.ground_field_v2.publication_baselines import kriging
    xy=np.array([[0.,0.],[100.,0.],[0.,100.]])
    q=np.array([[20.,30.],[80.,60.]])
    p={'family':'exponential','sill':20.,'range_km':100.,'nugget':2.}
    mu,cov=kriging(xy,np.full(3,5.),q,p)
    np.testing.assert_allclose(mu,5,atol=1e-10)
    assert np.linalg.eigvalsh(cov).min()>0
    from scipy.spatial.distance import cdist
    k=20*np.exp(-cdist(xy,xy)/100)+2*np.eye(3)
    kq=20*np.exp(-cdist(q,xy)/100);qq=20*np.exp(-cdist(q,q)/100)+2*np.eye(2)
    inv=np.linalg.inv(k);t=1-kq@inv@np.ones(3)
    expected=qq-kq@inv@kq.T+np.outer(t,t)/(np.ones(3)@inv@np.ones(3))
    np.testing.assert_allclose(cov,expected,atol=1e-7)


def test_features_causal_and_physical_group_isolation():
    from research.ground_field_v2.publication_baselines import make_features,guard_context
    train=np.full((200,3,3),10.,dtype='f4');geo=np.zeros((3,8),dtype='f4');geo[:,0]=[0,.1,.2]
    a=make_features(train,170,np.array([0,1]),geo,geo[[2]],470000)
    train[171:]=999;train[:,2]=999
    b=make_features(train,170,np.array([0,1]),geo,geo[[2]],470000)
    np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError,match='physical'):
        guard_context([0],[2],[7,8,7],[0,1,2])
    with pytest.raises(ValueError,match='fit'):
        guard_context([1],[2],[7,8,9],[0,2])


def test_gpt3_constant_grid_and_units():
    from research.ground_field_v2.publication_gpt3 import GPT3,askne_wet
    grid=np.zeros((180*360,64));grid[:,2]=100000;grid[:,7]=280;grid[:,12]=5
    grid[:,17]=-6.5;grid[:,34]=2;grid[:,39]=270
    g=GPT3(grid);e,tm,la=g.parameters(np.array([438288]),np.array([40.]),np.array([-120.]),np.array([0.]))
    vapor=.005*100000/(.622+.378*.005)/100
    np.testing.assert_allclose(e,vapor)
    np.testing.assert_allclose(tm,270);np.testing.assert_allclose(la,2)
    expected=1e-6*((64.79-77.604*18.0152/28.9644)+377600/270)*(8.3143/.028965)/(3*9.80665)*vapor*1000
    np.testing.assert_allclose(askne_wet(e,tm,la),expected)
    assert askne_wet(10.9621,273.872,2.8071)==pytest.approx(117.6,abs=.05)


def test_empty_kriging_returns_prior_not_nan():
    from research.ground_field_v2.publication_baselines import kriging
    mu,cov=kriging(np.zeros((0,2)),np.zeros(0),np.array([[0.,0.],[10.,0.]]),{'family':'matern32','sill':20.,'range_km':100.,'nugget':2.})
    np.testing.assert_array_equal(mu,0);np.testing.assert_allclose(np.diag(cov),22.)


def test_feature_schema_and_zwd_prefix_ignores_meteorology():
    from research.ground_field_v2.publication_baselines import make_features,feature_names,BASE_FEATURES,CHANNEL_FEATURES
    rng=np.random.default_rng(5);data=rng.normal(size=(180,4,3));geo=rng.normal(size=(4,8))
    a=make_features(data,170,[0,1,2],geo,geo[[3]],440000)
    data[:,:,1:]=999;b=make_features(data,170,[0,1,2],geo,geo[[3]],440000)
    assert a.shape[1]==len(feature_names())==422
    np.testing.assert_array_equal(a[:,:BASE_FEATURES+CHANNEL_FEATURES],b[:,:BASE_FEATURES+CHANNEL_FEATURES])
    assert not np.array_equal(a,b)


def test_kriging_query_subset_permutation_consistency():
    from research.ground_field_v2.publication_baselines import kriging
    rng=np.random.default_rng(7);xy=rng.normal(size=(8,2))*100;q=rng.normal(size=(5,2))*100;v=rng.normal(size=8)
    p={'family':'matern32','sill':30.,'range_km':120.,'nugget':.8}
    a,c=kriging(xy,v,q,p);indices=[3,0,4];b,d=kriging(xy,v,q[indices],p)
    np.testing.assert_allclose(b,a[indices]);np.testing.assert_allclose(d,c[np.ix_(indices,indices)])


def test_gpt3_season_leap_and_longitude_periodicity():
    from research.ground_field_v2.publication_gpt3 import GPT3
    grid=np.zeros((64800,64));grid[:,2]=100000;grid[:,7]=280;grid[:,12]=5;grid[:,13]=1;grid[:,34]=2;grid[:,39]=270
    g=GPT3(grid);hours=np.array(['2016-02-29T12','2019-12-31T23'],dtype='datetime64[h]').astype('i8')
    a=g.predict(hours,[40],[-120],[1500]);b=g.predict(hours,[40],[240],[1500]);np.testing.assert_array_equal(a,b)
    assert a[0,0]!=a[1,0] and np.isfinite(a).all()


def test_terminal_gate_rejects_unpublished_freeze(tmp_path,monkeypatch):
    import json
    from research.ground_field_v2 import publication_evaluate as ev
    from gnss_field.ground_field.data import sha
    frozen={'contract_manifest':{'files':{}},'models':{}}
    monkeypatch.setattr(ev,'OUT',tmp_path);monkeypatch.setattr(ev,'EVIDENCE',tmp_path)
    path=tmp_path/'FREEZE_2020.json';path.write_text(json.dumps(frozen))
    (tmp_path/'freeze_publication.json').write_text(json.dumps({'remote_verified':False,'freeze_sha256':sha(path)}))
    with pytest.raises(PermissionError,match='not verified'):ev.validate_terminal_gate(frozen)
    (tmp_path/'freeze_publication.json').write_text(json.dumps({'remote_verified':True,'freeze_sha256':sha(path),'commit':'fake'}))
    with pytest.raises(PermissionError,match='Invalid frozen commit'):ev.validate_terminal_gate(frozen)


def test_terminal_resume_finalizes_after_last_progress(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from research.ground_field_v2 import publication_evaluate as ev
    monkeypatch.setattr(ev,'OUT',tmp_path)
    folder=tmp_path/'evaluation2020'/'k';folder.mkdir(parents=True)
    for name in ev.NAMES:np.save(folder/(name+'.npy'),np.ones((8790,2,7),dtype='f4'))
    np.save(folder/'kriging_variance.npy',np.ones((8790,2),dtype='f4'))
    np.save(folder/'kriging_pair_variance.npy',np.ones((8790,1),dtype='f4'))
    np.save(folder/'kriging_condition_count.npy',np.ones(8790,dtype='f4'))
    (folder/'progress.json').write_text(json.dumps({'completed_origins':8790}))
    ds=SimpleNamespace(geo={'test':np.zeros((2,8))},layouts={'k':[0]})
    ev.forecast_layout(ds,{'kriging':{'beta':[0]*6}},None,None,'k')
    assert (folder/'complete.json').exists()


def test_probability_h0_covariance_matches_analytic_reference():
    from research.ground_field_v2.publication_evaluate import probability_report
    from research.ground_field_v2.rolling import gaussian_crps
    e=np.array([[1.,2.],[-1.,np.nan]]);var=np.full((2,2),4.);pv=np.full((2,1),6.)
    # Include one pair per bin for a well-defined finite report.
    pairs=(np.zeros(4,dtype=int),np.ones(4,dtype=int),np.arange(4))
    r=probability_report(e,var,np.broadcast_to(pv,(2,4)),pairs)
    assert r['marginal_crps_mm']==pytest.approx(np.nanmean(gaussian_crps(e,2)))
    assert r['pair_crps_mm']['0']==pytest.approx(gaussian_crps(-1,np.sqrt(6)))


def test_terminal_report_chain_synthetic(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from gnss_field.ground_field.data import sha
    from research.ground_field_v2 import publication_evaluate as ev
    monkeypatch.setattr(ev,'ROOT',tmp_path);monkeypatch.setattr(ev,'OUT',tmp_path/'out');monkeypatch.setattr(ev,'EVIDENCE',tmp_path/'evidence')
    monkeypatch.setattr(ev,'status',lambda *a,**k:None)
    original_weights=ev.block_weights;monkeypatch.setattr(ev,'block_weights',lambda n,r,s:original_weights(n,10,s))
    ev.EVIDENCE.mkdir();(ev.EVIDENCE/'FREEZE_2020.json').write_text('{}')
    key='k_0.2';folder=ev.OUT/'evaluation2020'/key;folder.mkdir(parents=True)
    old=tmp_path/'artifacts/ground_field_v2/rolling_audit_2020'/key;old.mkdir(parents=True)
    refs=['v24_hybrid_17','v24_hybrid_42','v25_tp_17','v25_tp_42','idw_height3000','climatology']
    receipt={'pair_a':[0],'pair_b':[1],'pair_strata':[0]}
    for directory,names in [(folder,ev.NAMES),(old,refs)]:
        for name in names:np.save(directory/(name+'.npy'),np.full((8790,2,7),81,dtype='f4'))
        saved=dict(receipt,files={p.name:sha(p) for p in directory.glob('*.npy')})
        (directory/'complete.json').write_text(json.dumps(saved))
    np.save(folder/'kriging_variance.npy',np.full((8790,2),4,dtype='f4'));np.save(folder/'kriging_pair_variance.npy',np.full((8790,1),6,dtype='f4'))
    np.save(folder/'kriging_condition_count.npy',np.full(8790,20,dtype='f4'))
    original_summary=tmp_path/'experiments/us/20261211_ground_field_v2_final_e5_rolling';original_summary.mkdir(parents=True)
    (original_summary/'summary.json').write_text(json.dumps({'layouts':{key:{'probability':{'tp_rank64':{'by_lead':{'0':{'crps_mm':1.}}}}}}}))
    ds=SimpleNamespace(geo={'test':np.zeros((2,8))},layouts={key:[0]})
    ev.report_terminal(ds,{},np.full((8784,2),80,dtype='f4'))
    report=json.loads((ev.EVIDENCE/'summary.json').read_text(encoding='utf8'))
    assert report['primary_composite_mm']['xgb_tp_17']==1
    assert report['layouts'][key]['frozen_neural_h0_probability_reference']['tp_rank64']['crps_mm']==1
    assert json.loads((ev.EVIDENCE/'completion.json').read_text())['status']=='COMPLETE'
