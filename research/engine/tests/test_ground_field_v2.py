"""Contract tests: perturb future/late data, grouped splits and real covariance math."""
import importlib.util
import numpy as np
import pytest
import torch


def api():
    assert importlib.util.find_spec('gnss_field.ground_field.data') is not None, 'Ground Field data API not implemented'
    from gnss_field.ground_field import data
    return data


def test_relative_tokens_reject_future_and_late_observations():
    d=api(); hours=np.arange(200); raw=np.arange(200,dtype='f4')[:,None,None]
    available=hours[:,None,None]+np.zeros_like(raw)
    a=d.tokenize(raw,hours,167,168,np.array([0.]),np.array([1.]),available)
    assert a.shape==(1,72,10)
    assert a[0,0,0]==1 and a[0,47,0]==142 and a[0,-1,0]==167
    raw[168:]=1e6
    assert np.array_equal(a,d.tokenize(raw,hours,167,168,np.array([0.]),np.array([1.]),available))
    available[167]=180;raw[167]=np.nan
    b=d.tokenize(raw,hours,167,168,np.array([0.]),np.array([1.]),available)
    raw[167]=1e8
    assert np.array_equal(b,d.tokenize(raw,hours,167,168,np.array([0.]),np.array([1.]),available))
    assert np.isfinite(b).all() and b[0,-1,1]==0


def test_missing_history_and_window_lengths():
    d=api()
    for length,tokens in [(72,40),(168,72),(336,128)]:
        raw=np.full((length,2,1),np.nan,dtype='f4')
        out=d.tokenize(raw,np.arange(length),length-1,length,np.array([0.]),np.array([1.]))
        assert out.shape==(2,tokens,10) and np.isfinite(out).all()
        assert (out[...,1]==0).all()


def test_split_keeps_physical_groups_and_spatial_blocks_together():
    d=api(); import pandas as pd
    f=pd.DataFrame({'station':[f'S{i}' for i in range(60)],'x':np.arange(60)*70000.,'y':np.zeros(60),'height':np.arange(60)*30.,'coast_km':np.arange(60)*10.,'physical_group':np.arange(60)})
    f.loc[59,'physical_group']=0
    a=d.assign_roles(f);b=d.assign_roles(f.sample(frac=1,random_state=3))
    assert a.set_index('station').role.to_dict()==b.set_index('station').role.to_dict()
    assert a.groupby('unit').role.nunique().max()==1
    assert a.groupby('physical_group').role.nunique().max()==1
    assert set(a.role)=={'train','dev','test'}


def test_raw_reader_never_opens_test_role(tmp_path):
    d=api()
    with pytest.raises(PermissionError):d.read_station(tmp_path/'missing.gz','TEST','test')


def test_parser_independent_qc_and_excludes_2020():
    d=api()
    lines=[' S001 19:001:00000 0 0 999 30 0 0 0 280 900 0',
           ' S001 19:001:03600 0 0 nan 40 0 0 0 999 900 0',
           ' S001 20:001:00000 0 0 0 999 0 0 0 280 900 0']
    h,v=d.parse_records(lines,'S001')
    assert v.shape==(2,3) and v[1,0]==40 and np.isnan(v[1,1])
    assert h.max()<int(np.datetime64('2020-01-01','h').astype('i8'))


def model_api():
    assert importlib.util.find_spec('gnss_field.ground_field.model') is not None, 'Ground Field model API not implemented'
    from gnss_field.ground_field import model
    return model


def test_low_rank_nll_matches_dense_missing_labels_and_gradients():
    m=model_api();torch.manual_seed(12)
    f=torch.randn(2,10,3,dtype=torch.double,requires_grad=True);d=torch.rand(2,10,dtype=torch.double)+.5
    mu=torch.randn(2,10,dtype=torch.double,requires_grad=True);y=torch.randn(2,10,dtype=torch.double);mask=torch.ones_like(y,dtype=torch.bool);mask[:,2]=False;y[:,2]=float('nan')
    actual=m.gaussian_nll(mu,f,d,y,mask)
    vals=[]
    for i in range(2):
        k=mask[i];cov=f[i,k]@f[i,k].T+torch.diag(d[i,k]**2)
        vals.append(-torch.distributions.MultivariateNormal(mu[i,k],covariance_matrix=cov).log_prob(y[i,k])/k.sum())
    torch.testing.assert_close(actual,torch.stack(vals).mean())
    actual.backward();assert torch.isfinite(f.grad).all() and torch.isfinite(mu.grad).all()


def test_query_order_subsets_duplicates_missing_and_sampling():
    m=model_api();torch.manual_seed(3)
    net=m.GroundField(width=32,rank=4).eval()
    obs=m.ObservationBatch(torch.randn(1,4,40,10),torch.randn(1,4,8),torch.ones(1,4,dtype=torch.bool))
    geom=torch.randn(1,3,8);leads=torch.tensor([0.,6.]);q=m.ForecastRequest(geom,leads,('a','b','c'))
    with torch.no_grad():
        a=net(obs,q);b=net(obs,m.ForecastRequest(geom[:,[2,0]],leads,('c','a')))
        dup=net(obs,m.ForecastRequest(geom[:,[0,0]],leads,('a','a')))
    torch.testing.assert_close(a.mean[:,[2,0]],b.mean,atol=1e-5,rtol=1e-5)
    ix=torch.tensor([4,5,0,1]);torch.testing.assert_close(a.covariance()[0][ix][:,ix],b.covariance()[0],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(dup.covariance()[0,:2,:2],dup.covariance()[0,:2,2:])
    eig=torch.linalg.eigvalsh(a.covariance());assert eig.min()>0
    draws=a.sample(12000);torch.testing.assert_close(draws.mean(0),a.mean,atol=.04,rtol=.05)
    empirical=torch.cov(draws[:,0].flatten(1).T);torch.testing.assert_close(empirical,a.covariance()[0],atol=.06,rtol=.12)
    obs.station_mask[:]=False;obs.tokens[:]=float('nan')
    assert torch.isfinite(net(obs,q).mean).all()


def test_dataset_refuses_test_and_2020_and_excludes_context_targets(tmp_path):
    d=api()
    assert hasattr(d,'FieldDataset'), 'dataset not implemented'
    hours=np.arange(np.datetime64('2018-12-01','h').astype('i8'),np.datetime64('2020-01-01','h').astype('i8'))
    np.save(tmp_path/'hours.npy',hours)
    for role,n in [('train',6),('dev',2)]:np.save(tmp_path/(role+'.npy'),np.ones((len(hours),n,3),dtype='f4')*100)
    np.savez(tmp_path/'geometry.npz',train=np.zeros((6,8),dtype='f4'),dev=np.zeros((2,8),dtype='f4'),train_ids=np.array(list('abcdef')),dev_ids=np.array(list('gh')),train_groups=np.arange(6))
    import json
    (tmp_path/'normalization.json').write_text(json.dumps({'mean':[100.],'std':[20.]}))
    ds=d.FieldDataset(tmp_path)
    with pytest.raises(PermissionError):ds.batch(int(hours[-1])+1,[0],[0],'dev')
    with pytest.raises(PermissionError):ds.batch(int(hours[-1]),[0],[0],'test')
    with pytest.raises(ValueError):ds.batch(int(hours[200]),[0],[0],'train')
    for issue,c,q,leads in [(int(hours[0])-1,[0],[2],(0,)),(int(hours[0]),[0],[2],(-1,)),(int(hours[200]),[-1],[2],(0,)),(int(hours[200]),[0],[-1],(0,))]:
        with pytest.raises(ValueError):ds.batch(issue,c,q,'train',leads=leads)
    obs,req,y,mask=ds.batch(int(hours[200]),[0,1],[2,3],'train')
    assert obs.tokens.shape==(1,2,72,10) and y.shape==(1,2,7) and mask.all()
    # Label perturbation changes supervision, never observation inputs.
    a=np.load(tmp_path/'train.npy',mmap_mode='r+');a[:,2:,0]=300;a.flush()
    obs2,req2,y2,mask2=ds.batch(int(hours[200]),[0,1],[2,3],'train')
    torch.testing.assert_close(obs.tokens,obs2.tokens);assert not torch.equal(y,y2)


def test_training_gate_and_actual_parameter_update(tmp_path):
    assert importlib.util.find_spec('gnss_field.ground_field.training') is not None, 'training API not implemented'
    from gnss_field.ground_field.training import validate_activation,optimization_step
    with pytest.raises(ValueError):validate_activation({'authorized':False})
    m=model_api();torch.manual_seed(7);net=m.GroundField(width=32,rank=4)
    obs=m.ObservationBatch(torch.randn(1,3,40,10),torch.randn(1,3,8),torch.ones(1,3,dtype=torch.bool))
    req=m.ForecastRequest(torch.randn(1,2,8),torch.tensor([0.,6.]),('a','b'))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    before=net.mean_head.weight.detach().clone()
    record=optimization_step(net,opt,(obs,req,torch.zeros(1,2,2),torch.ones(1,2,2,dtype=torch.bool)),.1)
    assert np.isfinite(record['loss']) and not torch.equal(before,net.mean_head.weight)
    assert net.factor_head.weight.grad is not None


def test_repeated_leads_are_same_random_variable():
    m=model_api();net=m.GroundField(width=32,rank=4).eval()
    obs=m.ObservationBatch(torch.randn(1,2,40,10),torch.randn(1,2,8),torch.ones(1,2,dtype=torch.bool))
    p=net(obs,m.ForecastRequest(torch.randn(1,1,8),torch.tensor([0.,0.]),('a',)))
    torch.testing.assert_close(p.covariance()[0,0,0],p.covariance()[0,0,1])


def test_duplicate_supervision_counts_once_and_rejects_conflicts():
    m=model_api();mu=torch.zeros(1,3);f=torch.zeros(1,3,2);d=torch.ones(1,3);y=torch.tensor([[1.,1.,3.]]);mask=torch.ones_like(y,dtype=torch.bool)
    got=m.gaussian_nll(mu,f,d,y,mask,inverse=torch.tensor([0,0,1]))
    expected=m.gaussian_nll(mu[:,[0,2]],f[:,[0,2]],d[:,[0,2]],y[:,[0,2]],mask[:,[0,2]])
    torch.testing.assert_close(got,expected)
    y[0,1]=2
    with pytest.raises(ValueError):m.gaussian_nll(mu,f,d,y,mask,inverse=torch.tensor([0,0,1]))


def test_update_budget_counts_optimizer_steps_not_missing_draws():
    from gnss_field.ground_field import training
    assert hasattr(training,'bounded_updates'), 'actual update counter missing'
    m=model_api();net=m.GroundField(width=32,rank=4);opt=torch.optim.AdamW(net.parameters())
    obs=m.ObservationBatch(torch.randn(1,2,40,10),torch.randn(1,2,8),torch.ones(1,2,dtype=torch.bool))
    req=m.ForecastRequest(torch.randn(1,1,8),torch.tensor([0.,6.]),('a',));calls=[]
    def draw():
        calls.append(1);mask=torch.full((1,1,2),len(calls)%2==0,dtype=torch.bool)
        return (obs,req,torch.zeros(1,1,2),mask),len(calls)
    records=list(training.bounded_updates(net,opt,draw,2,1,.1,60))
    assert len(records)==2 and records[-1]['step']==2 and records[-1]['draws']==4


def test_unknown_explicit_arrival_is_not_visible():
    d=api();raw=np.ones((72,1,1),dtype='f4');arrival=np.full_like(raw,np.nan)
    a=d.tokenize(raw,np.arange(72),71,72,np.zeros(1),np.ones(1),arrival)
    assert (a[...,1]==0).all()


def test_activation_covers_all_planned_runs():
    from gnss_field.ground_field.training import validate_activation
    cfg=dict(authorized=True,gpu_hours=1,updates=10,candidate_limit=1,minimum_effect=.1,noninferiority_margin=.2,optimizer={'lr':.001},warmup=2,loss_weights={'nll':.1},evaluation_year=2019)
    with pytest.raises(ValueError):validate_activation(cfg)
