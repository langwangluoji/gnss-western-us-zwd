import torch
from gnss_field.ground_field.v24 import HybridField, gate_context, LateSelection
from gnss_field.ground_field.v22 import EvolvingField
from gnss_field.ground_field.model import ObservationBatch, ForecastRequest


def batch():
    torch.manual_seed(8)
    obs=ObservationBatch(torch.randn(1,4,8,10),torch.randn(1,4,8)*.1,torch.ones(1,4,dtype=torch.bool))
    req=ForecastRequest(torch.randn(1,3,8)*.1,torch.tensor([0.,1.,6.]),('a','b','c'))
    return obs,req


def test_shared_initialization_and_strict_legacy():
    torch.manual_seed(17);a=EvolvingField(width=32)
    torch.manual_seed(17);b=HybridField(width=32)
    for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    c=EvolvingField(width=32);c.load_state_dict(a.state_dict(),strict=True)


def test_context_tie_empty_and_sample_independence():
    q=torch.zeros(2,1,8);s=torch.zeros(2,2,8)
    s[:,:,0]=torch.tensor([-.05,.05]);s[:,:,2]=torch.tensor([.3,.1])
    valid=torch.tensor([[True,True],[False,False]])
    x=gate_context(q,s,valid,torch.zeros(2,1))
    assert torch.isfinite(x).all() and x[1,0,0]==0
    torch.testing.assert_close(x[0,0,2],torch.tensor(.3))
    torch.testing.assert_close(x,gate_context(q,s.flip(1),valid.flip(1),torch.zeros(2,1)))
    assert x[0,0,3]==2/908 and x[1,0,3]==0


def test_hybrid_query_station_invariance_and_backward():
    obs,req=batch();net=HybridField(width=32).eval()
    p=net(obs,req)
    sub=ForecastRequest(req.geometry[:,[2,0,0]],req.leads,('c','a','a'))
    torch.testing.assert_close(net(obs,sub).mean,p.mean[:,[2,0,0]],atol=2e-5,rtol=2e-5)
    perm=torch.tensor([3,1,0,2])
    other=ObservationBatch(obs.tokens[:,perm],obs.geometry[:,perm],obs.station_mask[:,perm])
    torch.testing.assert_close(net(other,req).mean,p.mean,atol=2e-5,rtol=2e-5)
    p.mean.square().mean().backward()
    assert net.decode_point.attention.in_proj_weight.grad.abs().sum()>0
    assert net.gate[-1].weight.grad.abs().sum()>0
    obs.station_mask.zero_();obs.tokens[:]=float('nan')
    assert torch.isfinite(net(obs,req).mean).all()


def test_late_patience_and_restore():
    s=LateSelection()
    for step in (1000,5000,19000):s.observe(10.,step)
    assert s.stale==0
    s.observe(11.,20000)
    assert s.best_saved==10 and s.best_patience==11 and s.stale==0
    s.observe(10.99,21000);assert s.stale==1
    r=LateSelection(**s.__dict__)
    for x in (s,r):x.observe(10.95,22000)
    assert s==r and s.stale==0


def test_selection_gates_and_macro_missing():
    import numpy as np
    from research.ground_field_v2.v24_evaluate import decision,mean_stats,spatial_scores
    aux=[{'delta_mm':.05,'ci95_mm':[-.1,.14]}]*2
    assert decision([-.2,-.1],[-.2,-.01],[.05,-.3],aux)
    assert not decision([-.2,.01],[-.2,-.01],[.05,-.3],aux)
    assert not decision([-.2,-.1],[-.2,.01],[.05,-.3],aux)
    e=np.array([[[3.,float('nan')],[3.,4.]]]);m=np.isfinite(e)
    assert mean_stats(e,m)['station_macro_rmse_mm']==3.5
    e2=np.array([[[0.]],[[10.]]])
    assert mean_stats(e2,np.ones_like(e2,dtype=bool))['station_macro_rmse_mm']==5.
    assert np.isfinite(spatial_scores(e,m,np.array([0,1]),n=20)).all()


def test_dev_units_follow_model_station_order(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from research.ground_field_v2.v24_evaluate import development_units
    (tmp_path/'split.csv').write_text('station,role,unit\nb,dev,12\na,dev,8\nx,train,4\n')
    ds=SimpleNamespace(path=tmp_path,geometry={'dev_ids':np.array(['a','b'])})
    np.testing.assert_array_equal(development_units(ds),[8,12])


def test_diagnostic_pipeline_preserves_population_mask(tmp_path,monkeypatch):
    import numpy as np
    from research.ground_field_v2 import v24_evaluate as audit
    class Data:
        std=np.array([1.]);mean=np.array([0.])
        geometry={'dev':np.zeros((3,8),dtype='f4')}
        geometry['dev'][:,0]=[0,.02,.04]
        def batch(self,issue,context,query,role,leads=tuple(range(7))):
            obs,req=batch()
            req.geometry=torch.from_numpy(self.geometry['dev'][None].copy())
            req.leads=torch.tensor(leads,dtype=torch.float32)
            req.target_hours=torch.from_numpy((issue+np.array(leads))[None])
            return obs,req,torch.ones(1,3,len(leads)),torch.ones(1,3,len(leads),dtype=torch.bool)
    ds=Data();net=HybridField(width=32).eval()
    origins=(np.datetime64('2019-02-01','h').astype('i8')+np.arange(2)*24).tolist()
    keys=[f'{s}_{d}' for s in (20261210,20261211,20261212) for d in (.1,.2,.4)]
    cfg={'origins':origins,'split':{'layouts':{k:[0,1,2,3] for k in keys}},'seeds':[17]}
    arr={'errors':np.zeros((9,2,3,7)),'mask':np.ones((9,2,3,7),bool),'origins':np.array(origins),'layouts':np.array(keys)}
    monkeypatch.setattr(audit,'EVIDENCE',tmp_path)
    monkeypatch.setattr(audit.ev,'arrays',lambda *args:arr)
    monkeypatch.setattr(audit.ev,'restore',lambda *args:net)
    audit.diagnostics(ds,cfg,'hybrid')
    import json
    report=json.loads((tmp_path/'diagnostics/hybrid_17.json').read_text())
    assert report['ood_sensitivity']['fixed']['0']['count']==36
