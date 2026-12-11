import numpy as np
import pytest
from research.ground_field_v2.rolling import target_aligned,rolling_metrics,gaussian_crps,year_hours,RollingDataset


def test_target_alignment_and_self_correction():
    # Prediction equals its target timestamp; six warmup origins included.
    pred=np.arange(-6,10)[:,None,None]+np.arange(7)[None,None,:]
    aligned=target_aligned(pred,10)
    np.testing.assert_array_equal(aligned[:,:,0],np.arange(10)[:,None])
    np.testing.assert_array_equal(aligned[:,:,6],aligned[:,:,0])
    result=rolling_metrics(aligned,np.arange(10)[:,None].astype(float))
    assert result['leads']['6']['rmse_macro_mm']==0
    assert result['revisions']['6']['rms_mm']==0
    assert result['revisions']['6']['self_correction_rate']==0
    assert len(year_hours(2019))==8760 and len(year_hours(2020))==8784


def test_crps_against_deterministic_integral():
    from scipy.integrate import quad
    from scipy.special import ndtr
    for error,sigma in [(0.,1.),(3.,2.),(-2.,.5)]:
        y=-error
        value=quad(lambda x:ndtr(x/sigma)**2,-np.inf,y)[0]+quad(lambda x:(1-ndtr(x/sigma))**2,y,np.inf)[0]
        assert gaussian_crps(error,sigma)==pytest.approx(value,abs=1e-8)


def test_observations_never_use_targets_and_tail_is_masked(tmp_path):
    import json
    start=np.datetime64('2018-12-20','h').astype('i8');end=np.datetime64('2020-01-01','h').astype('i8')
    hours=np.arange(start,end);train=np.ones((len(hours),2,3),dtype='f4')*np.array([80,280,900],dtype='f4')
    dev=np.ones((len(hours),1,3),dtype='f4')*80
    np.save(tmp_path/'hours.npy',hours);np.save(tmp_path/'train.npy',train);np.save(tmp_path/'dev.npy',dev)
    np.savez(tmp_path/'geometry.npz',train=np.zeros((2,8),dtype='f4'),dev=np.zeros((1,8),dtype='f4'),test=np.zeros((1,8),dtype='f4'),dev_ids=np.array(['q']),test_ids=np.array(['t']))
    cfg={'normalization':{'mean':[80.],'std':[40.]},'meteo_normalization':{'mean':[280.,900.],'std':[10.,100.]}}
    ds=RollingDataset(tmp_path,cfg,2019,'cpu')
    issue=int(np.datetime64('2018-12-31T18','h').astype('i8'));a,req=ds.observations(issue,[0])
    ds.targets=np.array(ds.targets);ds.targets[:]=999
    b,_=ds.observations(issue,[0]);np.testing.assert_array_equal(a.tokens,b.tokens)
    y,m=ds.labels(issue,np.arange(7));assert not m[:,:6].any() and m[:,6].all()
    issue=int(np.datetime64('2019-12-31T20','h').astype('i8'));y,m=ds.labels(issue,np.arange(7))
    assert m[:,:4].all() and not m[:,4:].any()


def test_terminal_parser_leap_hour_and_year_filter():
    from research.ground_field_v2.rolling_terminal import parse_terminal
    lines=['AAAA 20:060:00000 0 0 0 100 0 0 0 280 900 0',
           'AAAA 21:001:00000 malformed ignored',
           'AAAA 20:060:03600 0 0 0 101 0 0 0 281 901 0']
    h,v=parse_terminal(lines,'AAAA')
    assert h[0]==np.datetime64('2020-02-29T00','h').astype('i8') and h[1]-h[0]==1
    np.testing.assert_array_equal(v[:,0],[100,101])


def test_probability_covariance_scores_match_dense_reference():
    from research.ground_field_v2.rolling_probability import ProbabilityAccumulator
    q=2;r=2;rng=np.random.default_rng(17)
    mu=rng.normal(size=(q,7));y=rng.normal(size=(q,7));f=rng.normal(size=(q*7,r));d=np.ones(q*7)*.8
    acc=ProbabilityAccumulator(8,q,(np.array([0]),np.array([1]),np.array([0])))
    mask=np.ones_like(y,dtype=bool);mask[0,1]=False
    acc.update(6,mu,f,d,y,mask,np.ones(7,dtype=bool))
    cov=f@f.T+np.diag(d*d);valid=mask.ravel();e=(mu-y).ravel()[valid];c=cov[np.ix_(valid,valid)]
    expected=(e@np.linalg.solve(c,e)+np.linalg.slogdet(c)[1]+len(e)*np.log(2*np.pi))/(2*len(e))
    assert acc.data['nll'][6]==pytest.approx(expected,abs=1e-6)
    pair_sigma=np.sqrt(cov[0,0]+cov[7,7]-2*cov[0,7])
    assert acc.data['pair_sum'][0,0]==pytest.approx(gaussian_crps((mu-y)[0,0]-(mu-y)[1,0],pair_sigma))
    inc_sigma=np.sqrt(cov[8,8]+cov[7,7]-2*cov[8,7])
    assert acc.data['increment_sum'][1,0]==pytest.approx(gaussian_crps((mu-y)[1,1]-(mu-y)[1,0],inc_sigma))
    assert acc.data['point_count'][0,1]==0


def test_paired_calendar_bootstrap_identical_models_zero():
    from research.ground_field_v2.rolling_report import block_weights,paired_intervals
    w=block_weights(14,30);np.testing.assert_array_equal(w.sum(1),14)
    x={'sse':np.ones((14,4,7))*4,'count':np.ones((14,4,7))}
    result=paired_intervals(x,x,w,np.array([0,0,1,1]))
    np.testing.assert_array_equal(result['time_ci95_by_lead_mm'],0)
    np.testing.assert_array_equal(result['space_ci95_by_lead_mm'],0)


def test_probability_target_alignment_preserves_year_boundary_counts():
    from research.ground_field_v2.rolling_report import align_probability
    n=48;values=np.zeros((n+6,7,6));counts=np.zeros_like(values)
    for i in range(n+6):
        for h in range(7):
            target=i-6+h
            if 0<=target<n:
                values[i,h,:5]=target;counts[i,h,:5]=1+target%3
            if h<6 and 0<=target and target+1<n:
                values[i,h,5]=target+1;counts[i,h,5]=1+target%3
    aligned=align_probability(values);c=align_probability(counts)
    for h in range(7):np.testing.assert_array_equal(aligned[:,h,0],np.arange(n))
    np.testing.assert_array_equal(c.sum(0),counts.sum(0))
    np.testing.assert_array_equal((aligned*c).sum(0),(values*counts).sum(0))


def test_resume_final_checkpoint_without_completion(tmp_path):
    import json
    from types import SimpleNamespace
    from research.ground_field_v2.rolling_run import forecast_layout
    folder=tmp_path/'layout';folder.mkdir()
    for name in ('fake','idw_height3000','climatology'):np.save(folder/(name+'.npy'),np.zeros((8,1,7),dtype='f4'))
    np.savez(folder/'checkpoint.npz')
    (folder/'progress.json').write_text(json.dumps({'year':2019,'layout':'layout','completed_origins':8,'checkpoint':'checkpoint.npz'}))
    ds=SimpleNamespace(year=2019,year_hours=np.arange(2),role='dev',geometry={'dev':np.zeros((1,8))})
    manifest={'layouts':{'layout':[]}}
    forecast_layout(ds,{'fake':(None,None)},manifest,{'climatology_coefficients':[]},'layout',tmp_path)
    assert (folder/'complete.json').exists() and (folder/'probability_summary.json').exists()
    with pytest.raises(ValueError,match='identity'):
        forecast_layout(ds,{'fake':(None,None)},{'layouts':{'layout':[1]}},{},'layout',tmp_path)


def test_terminal_gate_rejects_forged_completion_before_source_access(tmp_path):
    import json
    from research.ground_field_v2.rolling_terminal import prepare_terminal
    receipt=tmp_path/'complete.json';receipt.write_text(json.dumps({'status':'RUNNING','year':2019}))
    with pytest.raises(PermissionError,match='Invalid Stage A'):
        prepare_terminal(tmp_path,tmp_path/'missing_data',tmp_path/'out',{'user_authorized_2020':True},receipt)
    assert not (tmp_path/'out').exists()


def test_terminal_synthetic_cross_year_history_and_tail(tmp_path):
    import json
    hours=np.arange(np.datetime64('2019-12-20','h').astype('i8'),np.datetime64('2021-01-01','h').astype('i8'))
    train=np.full((len(hours),1,3),80,dtype='f4');np.save(tmp_path/'hours.npy',hours);np.save(tmp_path/'train.npy',train)
    np.save(tmp_path/'test_2020_targets.npy',np.full((8784,1,1),90,dtype='f4'));(tmp_path/'ready.json').write_text('{}')
    np.savez(tmp_path/'geometry.npz',train=np.zeros((1,8),dtype='f4'),test=np.zeros((1,8),dtype='f4'),test_ids=['t'])
    cfg={'normalization':{'mean':[80.],'std':[40.]},'meteo_normalization':{'mean':[280.,900.],'std':[10.,100.]},'split':{'fit':[0]}}
    ds=RollingDataset(tmp_path,cfg,2020,'cpu',tmp_path);issue=int(year_hours(2020)[0])
    obs,req=ds.observations(issue,[0]);old,_=ds.observations(issue-6,[0])
    y,m=ds.labels(issue-6,np.arange(7));assert m.sum()==1 and y[0,6]==90
    a=obs.tokens.clone();ds.targets=np.zeros_like(ds.targets);b,_=ds.observations(issue,[0]);assert np.array_equal(a,b.tokens)
    y,m=ds.labels(int(year_hours(2020)[-4]),np.arange(7));assert m.sum()==4
    ds.train=np.array(ds.train);ds.train[ds.hours>issue]=999
    b,_=ds.observations(issue,[0]);assert np.array_equal(a,b.tokens)


def test_full_report_plumbing_synthetic_terminal_year(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from gnss_field.ground_field.data import sha
    from research.ground_field_v2 import rolling_report as report
    n=8784;q=2;key='test_0.2';folder=tmp_path/'out'/key;folder.mkdir(parents=True)
    names=[f'{model}_{seed}' for model in ('v24_latent','v24_hybrid','v25_tp') for seed in (17,42)]
    for name in names+['idw_height3000','climatology']:np.save(folder/(name+'.npy'),np.full((n+6,q,7),81,dtype='f4'))
    np.savez(folder/'probability.npz')
    (folder/'probability_summary.json').write_text('{}')
    (folder/'complete.json').write_text(json.dumps({'origins':n+6,'files':{p.name:sha(p) for p in folder.glob('*.npy')},'probability_checkpoint':'probability.npz'}))
    ds=SimpleNamespace(year=2020,year_hours=year_hours(2020),role='test',geometry={'test':np.zeros((q,8)),'test_ids':np.array(['a','b']),'train':np.zeros((1,8))},truth=lambda:np.full((n,q),80,dtype='f4'))
    manifest={'mode':'synthetic test','layouts':{key:[0]},'bootstrap_replicates':10,'probability_comparison':'same marginals'}
    monkeypatch.setattr(report,'diagnostic_panel',lambda *a:{'synthetic':True})
    report.finish_year(ds,{name:(None,None) for name in names},{},manifest,tmp_path/'out',tmp_path/'evidence')
    result=json.loads((tmp_path/'evidence'/'summary.json').read_text(encoding='utf8'))
    assert result['target_hours']==8784 and result['valid_stations']==2
    assert result['primary_20percent_composite_ranking_mm']['v25_tp']==1
    assert (tmp_path/'evidence'/'REPORT_2020_ROLLING.md').exists()
