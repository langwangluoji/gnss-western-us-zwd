"""Scientific regression tests for explicit locality and frozen-mean calibration."""
import importlib.util
import numpy as np
import torch
import pytest
from gnss_field.ground_field.model import GroundField,ObservationBatch,ForecastRequest


def sample():
    torch.manual_seed(17)
    obs=ObservationBatch(torch.randn(1,3,40,10),torch.randn(1,3,8),torch.ones(1,3,dtype=torch.bool))
    req=ForecastRequest(torch.randn(1,2,8),torch.tensor([0.,6.]),('a','b'))
    return obs,req


def test_null_fallback_cannot_change_nonempty_prediction():
    obs,req=sample();net=GroundField(width=32,rank=4,null_fallback_only=True).eval()
    with torch.no_grad():
        before=net(obs,req).mean;net.null.fill_(100);after=net(obs,req).mean
    torch.testing.assert_close(before,after,atol=0,rtol=0)
    obs.station_mask.zero_();assert torch.isfinite(net(obs,req).mean).all()


def test_explicit_attention_radius_uses_km_and_independent_heads():
    from gnss_field.ground_field.model import GeoAttention
    layer=GeoAttention(32,radii_km=(50,100,200,400))
    q=torch.zeros(1,1,8);k=torch.zeros(1,2,8);k[0,1,0]=.1
    bias=layer.geometric_bias(q,k)
    torch.testing.assert_close(bias[0,:,0,1],torch.tensor([-2.,-.5,-.125,-.03125]))
    assert bias.shape==(1,4,1,2)


def physical():
    assert importlib.util.find_spec('gnss_field.ground_field.refinement') is not None,'refinement API missing'
    from gnss_field.ground_field import refinement
    return refinement


def test_height_transport_sign_mask_and_zero_initial_residual():
    module=physical();obs,req=sample();obs.geometry.zero_();req.geometry.zero_();req.geometry[:,:,2]=1/3
    obs.tokens.zero_();obs.tokens[:,:,-1,0]=100;obs.tokens[:,:,-1,1]=1
    base=module.transport(obs,req,0.,1.,2000.)
    torch.testing.assert_close(base,torch.full((1,2,2),100*np.exp(-.5)),rtol=1e-5,atol=1e-5)
    net=GroundField(width=32,rank=4,physical_height_m=2000.,normalization=(0.,1.),null_fallback_only=True).eval()
    torch.testing.assert_close(net(obs,req).mean,base)
    obs.tokens[:,:,-1,1]=0
    assert (module.transport(obs,req,10.,2.,2000.)==0).all()


def test_covariance_calibration_preserves_mean_and_marginal_scale():
    module=physical();obs,req=sample();base=GroundField(width=32,rank=4).eval();net=module.CalibratedField(base,feature_dim=64,rank=4)
    before=net(obs,req);mean=before.mean.detach().clone()
    opt=torch.optim.Adam(net.scale.parameters(),lr=.01)
    opt.zero_grad();p=net(obs,req);loss=p.diagonal_std.square().mean();loss.backward();opt.step()
    torch.testing.assert_close(net(obs,req).mean,mean,atol=0,rtol=0)
    net.freeze_scale();net.use_correlation=True;p=net(obs,req);var=p.factor.square().sum(-1)+p.diagonal_std.square()
    opt=torch.optim.Adam(net.correlation.parameters(),lr=.01);opt.zero_grad();p.factor.square().sum().backward();opt.step()
    after=net(obs,req)
    torch.testing.assert_close(after.factor.square().sum(-1)+after.diagonal_std.square(),var,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(after.mean,mean,atol=0,rtol=0)
    assert all(not v.requires_grad for v in net.mean_model.parameters())
    assert all(not v.requires_grad for v in net.scale.parameters())


def test_internal_calibration_blocks_and_nested_layouts():
    module=physical();import pandas as pd
    f=pd.DataFrame({'station':[f'S{i}' for i in range(80)],'unit':np.arange(80)//2,'physical_group':np.arange(80)//2,'role':['train']*80})
    result=module.internal_split(f,seed=20261209)
    fit=np.array(result['fit']);cal=np.array(result['calibration'])
    assert len(fit)+len(cal)==80 and not set(f.unit[fit])&set(f.unit[cal])
    for seed in (20261210,20261211,20261212):
        layouts=result['layouts'];assert set(layouts[f'{seed}_0.1'])<=set(layouts[f'{seed}_0.2'])<=set(layouts[f'{seed}_0.4'])<=set(fit)
    assert module.internal_split(f,seed=20261209)==result


def test_transport_ignores_missing_values_in_partially_observed_context():
    module=physical();obs,req=sample();obs.geometry.zero_();req.geometry.zero_();obs.tokens.zero_();obs.tokens[:,:,-1,1]=1;obs.tokens[:,:,-1,0]=50
    obs.tokens[:,0,-1,0]=float('nan');obs.station_mask[:,0]=False
    torch.testing.assert_close(module.transport(obs,req,0.,1.,2000.),torch.full((1,2,2),50.))


def test_sampling_never_uses_internal_calibration_for_mean_training():
    module=physical()
    assert hasattr(module,'draw_indices'),'sampler API missing'
    split={'fit':list(range(15)),'calibration':list(range(15,20))};groups=np.arange(20)//2
    # Calibration and fit are block disjoint in production; use unique groups here.
    groups=np.arange(20)
    for _ in range(10):
        c,q=module.draw_indices(split,np.random.default_rng(_),groups,role='mean',queries=4)
        assert set(c)<=set(split['fit']) and set(q)<=set(split['fit']) and not set(c)&set(q)
        c,q=module.draw_indices(split,np.random.default_rng(_),groups,role='calibration',queries=4)
        assert set(c)<=set(split['fit']) and set(q)<=set(split['calibration'])


def test_calendar_bootstrap_counts_calendar_days_not_sparse_rows():
    import importlib.util
    assert importlib.util.find_spec('gnss_field.ground_field.statistics') is not None,'calendar bootstrap missing'
    from gnss_field.ground_field.statistics import calendar_block_weights
    start=int(np.datetime64('2019-01-01','h').astype('i8'))
    hourly=start+np.arange(365)*24
    full=calendar_block_weights(hourly,20,7,42)
    sparse=calendar_block_weights(hourly[::3],20,7,42)
    np.testing.assert_array_equal(sparse,full[:,::3]);np.testing.assert_array_equal(full.sum(1),np.full(20,365))
    with pytest.raises(ValueError):calendar_block_weights([start-24],20,7,42)


def test_resume_completed_training_only_evaluates(tmp_path,monkeypatch):
    import research.ground_field_v2.refine as r
    monkeypatch.setattr(r,'OUT',tmp_path)
    monkeypatch.setattr(r.torch.cuda,'set_rng_state',lambda *a:None)
    net=torch.nn.Linear(2,1);opt=torch.optim.AdamW(net.parameters(),lr=.001)
    monkeypatch.setattr(r,'build',lambda *a:net)
    monkeypatch.setattr(r,'mean_evaluate',lambda *a,**kw:{'score_h0_F6_macro_mm':1.})
    monkeypatch.setattr(r,'draw',lambda *a:pytest.fail('Completed run retrained'))
    folder=tmp_path/'ablation'/'original_42';folder.mkdir(parents=True)
    state={'model':net.state_dict(),'optimizer':opt.state_dict(),'step':2000,'best':1.,'stale':0,'numpy_rng':np.random.default_rng(42).bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.get_rng_state()}
    torch.save(state,folder/'last.pt');torch.save(state,folder/'best.pt')
    ds=type('Dataset',(),{'device':'cpu'})()
    r.mean_train(ds,{'learning_rate':.001},'original',42,True)
    import json
    assert json.loads((folder/'complete.json').read_text())['updates']==2000


def test_calibrated_checkpoint_preserves_correlation_mode():
    from gnss_field.ground_field.refinement import CalibratedField
    net=CalibratedField(torch.nn.Linear(1,1),feature_dim=4,rank=2)
    net.use_correlation=True
    restored=CalibratedField(torch.nn.Linear(1,1),feature_dim=4,rank=2)
    restored.load_state_dict(net.state_dict())
    features=torch.randn(1,3,4)
    for a,b in zip(net.distribution(features),restored.distribution(features)):torch.testing.assert_close(a,b)


def test_geographic_mask_excludes_keys_even_at_tiny_radius():
    from gnss_field.ground_field.model import GeoAttention
    net=GeoAttention(8,2,radii_km=(1.,1.)).eval()
    q=torch.randn(1,1,8);k=torch.randn(1,2,8);qgeo=torch.zeros(1,1,8);kgeo=torch.zeros(1,2,8);kgeo[0,0,0]=1.
    valid=torch.tensor([[True,False]])
    before=net(q,k,qgeo,kgeo,valid);k[:,1]+=100
    torch.testing.assert_close(before,net(q,k,qgeo,kgeo,valid))


def test_calibration_timeout_is_durable_and_resumable(tmp_path,monkeypatch):
    import research.ground_field_v2.refine as r
    monkeypatch.setattr(r,'OUT',tmp_path)
    base=torch.nn.Linear(2,1)
    monkeypatch.setattr(r,'build',lambda *a:base)
    source=tmp_path/'mean'/'point_local_17';source.mkdir(parents=True)
    torch.save({'model':base.state_dict(),'step':1000},source/'best.pt')
    cache=[(torch.randn(1,2,256),torch.zeros(1,2),torch.ones(1,2),torch.ones(1,2,dtype=torch.bool))]
    monkeypatch.setattr(r,'cached_calibration',lambda *a:cache)
    monkeypatch.setattr(r,'calibration_monitor',lambda *a:cache)
    monkeypatch.setattr(r,'calibration_score',lambda *a:.5)
    ticks=iter([0.,2.]);monkeypatch.setattr(r.time,'monotonic',lambda:next(ticks))
    ds=type('Dataset',(),{'device':'cpu'})();cfg={'scale_updates':1,'correlation_updates':1,'normalization':{'mean':[0.],'std':[1.]}}
    with pytest.raises(TimeoutError):r.calibrate(ds,cfg,'point_local',17,1.)
    dest=tmp_path/'calibration'/'point_local_17'
    saved=torch.load(dest/'scale.pt',weights_only=True)
    assert saved['step']==0 and 'numpy_rng' in saved and 'optimizer' in saved
    monkeypatch.setattr(r.time,'monotonic',lambda:0.)
    r.calibrate(ds,cfg,'point_local',17,1.)
    assert (dest/'complete.json').exists()
    assert torch.load(dest/'best.pt',weights_only=True)['model']['_extra_state']['use_correlation']
