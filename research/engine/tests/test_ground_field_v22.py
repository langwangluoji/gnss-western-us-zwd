import numpy as np
import pytest
import torch
from gnss_field.ground_field.model import GroundField, ObservationBatch, ForecastRequest


def example(leads=(0,1,6)):
    torch.manual_seed(42)
    tokens=torch.randn(1,4,72,10);tokens[...,1]=1
    obs=ObservationBatch(tokens,torch.randn(1,4,8)*.1,torch.ones(1,4,dtype=torch.bool))
    req=ForecastRequest(torch.randn(1,3,8)*.1,torch.tensor(leads,dtype=torch.float32),('a','b','c'))
    return obs,req


def test_small_improvement_saved_without_resetting_patience():
    from gnss_field.ground_field.v22 import Selection
    s=Selection();assert s.update(10.)
    assert s.update(9.98) and s.stale==1 and s.best_saved==9.98 and s.best_patience==10.
    assert s.update(9.94) and s.stale==0


def test_direction_zero_initialization_and_learning():
    from gnss_field.ground_field.v22 import DirectionalAttention
    from gnss_field.ground_field.model import GeoAttention
    torch.manual_seed(42);old=GeoAttention(32,radii_km=(50,100,200,400))
    new=DirectionalAttention(32,radii_km=(50,100,200,400));new.load_state_dict(old.state_dict(),strict=False)
    q=torch.randn(1,3,8);k=torch.randn(1,4,8)
    torch.testing.assert_close(old.geometric_bias(q,k),new.geometric_bias(q,k),atol=0,rtol=0)
    new.geometric_bias(q,k).sum().backward();assert new.edge[-1].weight.grad.abs().sum()>0


def test_query_clock_changes_empty_support_and_rejects_inconsistent_issue():
    from gnss_field.ground_field.v22 import EvolvingField
    obs,req=example();obs.station_mask.zero_();net=EvolvingField(width=32,query_clock=True).eval()
    req.target_hours=torch.tensor([[430000,430001,430006]])
    before=net(obs,req).mean
    req.target_hours+=12
    after=net(obs,req).mean
    assert torch.isfinite(after).all() and not torch.allclose(before,after)
    req.target_hours[0,1]+=1
    with pytest.raises(ValueError):net(obs,req)


@pytest.mark.parametrize('kwargs',[{}, {'history_frames':True}, {'history_frames':True,'rollout':True}, {'incremental':True}])
def test_query_subset_order_and_checkpoint(kwargs):
    from gnss_field.ground_field.v22 import EvolvingField
    obs,req=example();net=EvolvingField(width=32,**kwargs).eval()
    req.target_hours=torch.tensor([[430000,430001,430006]])
    allp=net(obs,req)
    sub=ForecastRequest(req.geometry[:,[2,0]],req.leads[[2,0]],('c','a'),req.target_hours[:,[2,0]])
    p=net(obs,sub)
    torch.testing.assert_close(p.mean,allp.mean[:,[2,0]][:,:,[2,0]],atol=1e-5,rtol=1e-5)
    restored=EvolvingField(width=32,**kwargs).eval();restored.load_state_dict(net.state_dict(),strict=True)
    torch.testing.assert_close(restored(obs,req).mean,allp.mean)


def test_historical_frames_do_not_read_later_tokens():
    from gnss_field.ground_field.v22 import EvolvingField
    obs,_=example();net=EvolvingField(width=32,history_frames=True).eval()
    a=net.encode_frames(obs);obs.tokens[:,:,-3:,:]=100
    b=net.encode_frames(obs)
    torch.testing.assert_close(a[:,:3],b[:,:3],atol=1e-5,rtol=1e-5)


def test_hole_keeps_farthest_and_trigger_uses_either_quantile():
    from gnss_field.ground_field.v22 import hole_context,hole_trigger
    geo=np.zeros((3,8));geo[:,0]=[0,.01,.02]
    kept,fallback=hole_context(np.arange(3),geo,geo[[0]],100)
    assert kept.tolist()==[2] and fallback
    assert hole_trigger([10,30],[10,50]) and not hole_trigger([10,45],[10,50])


def test_difference_loss_ignores_missing_adjacent_labels():
    from gnss_field.ground_field.v22 import difference_loss
    p=torch.tensor([[[0.,1.,4.]]],requires_grad=True);y=torch.tensor([[[0.,2.,float('nan')]]]);mask=torch.tensor([[[True,True,False]]])
    loss=difference_loss(p,y,mask);assert loss.item()==1
    loss.backward();assert torch.isfinite(p.grad).all() and p.grad[0,0,2]==0


def test_fixed_domain_uses_only_supplied_fit_population():
    from research.ground_field_v2.v22_run import fixed_domain
    x=np.zeros((3,8));x[:,:2]=[[1,2],[3,4],[2,3]]
    assert fixed_domain(x)['maximum_Mm']==[3.,4.]


def test_probability_optimizer_checkpoint_resume(tmp_path,monkeypatch):
    import research.ground_field_v2.v22_evaluate as e
    from gnss_field.ground_field.refinement import CalibratedField
    net=CalibratedField(torch.nn.Linear(1,1),feature_dim=4,rank=2)
    cache=[(torch.randn(1,2,4),torch.zeros(1,2),torch.ones(1,2),torch.ones(1,2,dtype=torch.bool))]
    monkeypatch.setattr(e,'calibration_score',lambda *a:.5)
    # First persistence boundary must save reproducible RNG state.
    real_save=torch.save
    def save(value,path):
        real_save(value,path)
        raise InterruptedError('test interruption after durable payload')
    monkeypatch.setattr(e.torch,'save',save)
    with pytest.raises(InterruptedError):e.optimize(net,cache,cache,None,{},tmp_path,'scale')
    saved=torch.load(tmp_path/'scale.tmp',weights_only=True)
    assert saved['step']==250 and 'bit_generator' in saved['rng']


def test_energy_score_perfect_deterministic_forecast():
    from research.ground_field_v2.v22_evaluate import energy_score
    score=energy_score(torch.zeros(3),torch.zeros(3,2),torch.zeros(3),torch.ones(3,dtype=torch.bool),42)
    assert score==0


def test_spatial_sensitivity_runs_to_report(tmp_path,monkeypatch):
    import research.ground_field_v2.v22_evaluate as e
    monkeypatch.setattr(e,'OUT',tmp_path);monkeypatch.setattr(e,'EVIDENCE',tmp_path/'evidence')
    (tmp_path/'split.csv').write_text('role,unit\ndev,a\ndev,b\n')
    origins=int(np.datetime64('2019-01-01','h').astype('i8'))+np.array([0,72])
    for seed in (17,42):
        folder=tmp_path/'calibration'/f'latent_{seed}';folder.mkdir(parents=True)
        arrays={mode:np.ones((3,2,1))*value for mode,value in [('diagonal',2),('rank32',1),('rank64',1)]}
        arrays.update({mode+'_energy':np.ones((3,2))*value for mode,value in [('diagonal',2),('rank32',1),('rank64',1)]})
        arrays.update({mode+'_increments':np.ones((3,2,2,1))*value for mode,value in [('diagonal',2),('rank32',1),('rank64',1)]})
        np.savez(folder/'probability.npz',**arrays,origins=origins,layouts=np.array(['a_0.2','b_0.2','c_0.2']),strata=np.array([0]),pair_a=np.array([0]),pair_b=np.array([1]))
    ds=type('Dataset',(),{'path':tmp_path})()
    e.sensitivity(ds,{'seeds':[17,42]},'latent')
    import json
    report=json.loads((tmp_path/'evidence'/'probability_comparison.json').read_text())
    assert report['modes']['rank32']['pair_F6_delta_mm']==-1.


def test_stage2_rejects_rollout_below_history_but_above_latent():
    from research.ground_field_v2.v22_evaluate import stage2_gate
    assert not stage2_gate([-1,-1],[-1.1,-.9],[1,1],[.8,1.2],0.)
    assert stage2_gate([-.2,-.3],[-.4,-.1],[-.3,-.4],[-.5,-.2],.15)


def test_spatial_pair_multiplicity_within_group_is_linear():
    from research.ground_field_v2.v22_evaluate import spatial_pair_weights
    result=spatial_pair_weights(np.array([3,3,2]),np.array([0,0]),np.array([1,2]),np.array([5,5,6]))
    np.testing.assert_array_equal(result,[3,6])


def test_sampling_schedule_is_atomic_and_manifest_is_repaired(tmp_path,monkeypatch):
    import research.ground_field_v2.v22_run as r
    monkeypatch.setattr(r,'OUT',tmp_path);monkeypatch.setattr(r,'EVIDENCE',tmp_path/'evidence')
    ds=type('Dataset',(),{'geometry':{'train':np.zeros((8,8)),'train_groups':np.arange(8)},'hours':np.array([403224])})()
    cfg={'mean_max_updates':1,'mean_microbatches':1,'queries':2,'split':{'fit':list(range(8)),'calibration':[]}}
    real=r.np.savez_compressed
    def interrupt(path,**arrays):real(path,**arrays);raise InterruptedError()
    monkeypatch.setattr(r.np,'savez_compressed',interrupt)
    with pytest.raises(InterruptedError):r.schedule(ds,cfg,17)
    assert not (tmp_path/'samples_17.npz').exists()
    monkeypatch.setattr(r.np,'savez_compressed',real)
    r.schedule(ds,cfg,17);manifest=tmp_path/'evidence'/'samples_17.json';manifest.unlink()
    r.schedule(ds,cfg,17);assert manifest.exists()


def test_completed_model_repairs_missing_evidence(tmp_path,monkeypatch):
    import research.ground_field_v2.v22_run as r
    monkeypatch.setattr(r,'OUT',tmp_path);monkeypatch.setattr(r,'EVIDENCE',tmp_path/'evidence')
    p=tmp_path/'mean'/'latent_17';p.mkdir(parents=True);(p/'complete.json').write_text('{"status":"MAX_UPDATES"}')
    r.train(None,{},'latent',17,None)
    assert (tmp_path/'evidence'/'mean'/'latent_17.json').exists()


def test_full_probability_evaluation_three_modes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import research.ground_field_v2.v22_evaluate as e
    from gnss_field.ground_field.refinement import CalibratedField
    monkeypatch.setattr(e,'OUT',tmp_path);monkeypatch.setattr(e,'EVIDENCE',tmp_path/'evidence')
    class Base(torch.nn.Module):
        def __init__(self):super().__init__();self.register_buffer('features',torch.randn(1,21,256))
        def forward(self,*a):return SimpleNamespace(mean=torch.zeros(1,3,7),features=self.features)
    class Data:
        geometry={'dev':np.array([[0.,0.]+[0.]*6,[.1,0.]+[0.]*6,[.4,0.]+[0.]*6])}
        std=[1.]
        def batch(self,*a):return None,None,torch.ones(1,3,7),torch.ones(1,3,7,dtype=torch.bool)
    folder=tmp_path/'mean'/'latent_17';folder.mkdir(parents=True)
    np.savez(folder/'mean_evaluation.npz',errors=-np.ones((1,1,3,7)),mask=np.ones((1,1,3,7),dtype=bool))
    (tmp_path/'calibration'/'latent_17').mkdir(parents=True)
    base=Base();nets={r:CalibratedField(base,rank=r) for r in (32,64)}
    cfg={'origins':[429552],'split':{'layouts':{'a_0.2':[0]}}}
    e.probability(Data(),cfg,'latent',17,nets)
    import json
    result=json.loads((tmp_path/'evidence'/'probability'/'latent_17.json').read_text())
    assert result['same_mean_and_marginals_verified']
    assert set(result['by_layout']['a_0.2'])=={'diagonal','rank32','rank64'}
