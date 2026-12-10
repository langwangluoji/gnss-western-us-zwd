import numpy as np
import pytest
import torch
from gnss_field.ground_field.model import ForecastRequest
from gnss_field.ground_field.v24 import HybridField
from gnss_field.ground_field.v25 import MeteoHybrid, MeteoObservation, meteo_tokens


def fixture():
    torch.manual_seed(8)
    tok=torch.randn(1,4,24,10);tok[...,1]=1
    obs=MeteoObservation(tok,torch.randn(1,4,8)*.1,torch.ones(1,4,dtype=torch.bool),torch.randn(1,4,24,6))
    req=ForecastRequest(torch.randn(1,3,8)*.1,torch.tensor([0.,1.,6.]),('a','b','c'))
    return obs,req


@pytest.mark.parametrize('st4',[False,True])
def test_initial_equivalence_learnability_and_queries(st4):
    obs,req=fixture()
    torch.manual_seed(17);base=HybridField(width=32)
    torch.manual_seed(17);net=MeteoHybrid(width=32,st4=st4)
    for key,v in base.state_dict().items():torch.testing.assert_close(net.state_dict()[key],v,rtol=0,atol=0)
    torch.testing.assert_close(net(obs,req).mean,base(obs,req).mean,rtol=0,atol=0)
    loss=net(obs,req).mean.square().mean();loss.backward()
    assert net.meteo_projection[-1].weight.grad.abs().sum()>0
    if st4:assert net.st4_projection.weight.grad.abs().sum()>0
    with torch.no_grad():net.meteo_projection[-1].weight.normal_(std=.01)
    sub=ForecastRequest(req.geometry[:,[2,0,0]],req.leads,('c','a','a'))
    torch.testing.assert_close(net(obs,sub).mean,net(obs,req).mean[:,[2,0,0]],atol=2e-5,rtol=2e-5)
    obs.station_mask.zero_();obs.tokens[:]=float('nan');obs.meteo[:]=float('nan')
    assert torch.isfinite(net(obs,req).mean).all()


def test_causal_station_encoding_and_channel_missingness():
    obs,req=fixture();net=MeteoHybrid(width=32)
    with torch.no_grad():net.meteo_projection[-1].weight.normal_(std=.01)
    before=net.station_history(obs).detach()
    obs.meteo[:,:,15:]+=100
    torch.testing.assert_close(before[:,:,:15],net.station_history(obs)[:,:,:15],atol=1e-6,rtol=1e-6)
    values=np.ones((168,2,2),dtype='f4')*np.array([280.,900.]);values[:10,0,0]=np.nan
    hours=np.arange(168);out=meteo_tokens(values,hours,167,168,[280,900],[10,100])
    assert out.shape==(2,72,6) and np.isfinite(out).all()
    assert out[0,0,2]==0 and out[0,0,3]==1
    assert out[0,0,0]==0


def test_disabled_bypass_loads_legacy_strictly():
    torch.manual_seed(17);base=HybridField(width=32)
    net=MeteoHybrid(width=32,meteo=False)
    net.load_state_dict(base.state_dict(),strict=True)


def test_float64_fit_only_statistics_and_grouped_calibration():
    from research.ground_field_v2.v25_run import fit_meteo_statistics, calibration_split
    from types import SimpleNamespace
    hours=np.arange(np.datetime64('2018-12-30','h').astype('i8'),np.datetime64('2019-01-02','h').astype('i8'))
    a=np.zeros((len(hours),4,3),dtype='f4');a[:,:,:]=[50,280,900]
    a[:,2:,1:]=1e8;a[48:,:,1:]=1e8
    a[0,0,1]=282;a[0,0,2]=902
    ds=SimpleNamespace(hours=hours,arrays={'train':a})
    result=fit_meteo_statistics(ds,[0,1])
    np.testing.assert_allclose(result['mean'],[280+2/96,900+2/96],rtol=0,atol=1e-10)
    groups=np.repeat(np.arange(10),np.arange(1,11))
    split=calibration_split(np.arange(len(groups)),groups)
    assert not set(groups[split['fit']])&set(groups[split['selection']])
    assert sorted(split['fit']+split['selection'])==list(range(len(groups)))


def test_meteo_dataset_reads_only_condition_past(tmp_path):
    import json
    from gnss_field.ground_field.v25 import MeteoDataset
    hours=np.arange(np.datetime64('2018-01-01','h').astype('i8'),np.datetime64('2018-01-11','h').astype('i8'))
    data=np.ones((len(hours),3,3),dtype='f4')*np.array([50,280,900],dtype='f4')
    np.save(tmp_path/'hours.npy',hours);np.save(tmp_path/'train.npy',data);np.save(tmp_path/'dev.npy',data)
    np.savez(tmp_path/'geometry.npz',train=np.zeros((3,8),dtype='f4'),dev=np.zeros((3,8),dtype='f4'),train_groups=np.arange(3),train_ids=np.array(['a','b','c']),dev_ids=np.array(['d','e','f']))
    (tmp_path/'normalization.json').write_text(json.dumps({'mean':[50],'std':[10]}))
    ds=MeteoDataset(tmp_path,meteo_mean=[280,900],meteo_std=[10,100]);ds.arrays['train']=data
    before=ds.batch(int(hours[180]),[0],[1])[0]
    data[181:,0,1:]=1e8;data[:,1:,1:]=1e8
    after=ds.batch(int(hours[180]),[0],[1])[0]
    torch.testing.assert_close(before.meteo,after.meteo,rtol=0,atol=0)
    data[:,0,0]=np.nan
    assert not ds.batch(int(hours[180]),[0],[1])[0].station_mask.any()
    with pytest.raises(PermissionError):ds.batch(int(np.datetime64('2020-01-01','h').astype('i8')),[0],[1])
    with pytest.raises(PermissionError):ds.batch(int(hours[180]),[0],[1],role='test')


def test_generator_identity_key_consistency_and_energy():
    from gnss_field.ground_field.v25_generation import LatentGenerator, keyed_draws, energy_score, ensemble_crps
    gen=LatentGenerator(context_dim=8,rank=4);ctx=torch.randn(1,8)
    z,e=keyed_draws(16,4,['a','b','a'],[0,6],17,'condition',device='cpu')
    torch.testing.assert_close(gen(z,ctx),z,rtol=0,atol=0)
    _,sub=keyed_draws(16,4,['b','a'],[6,0],17,'condition',device='cpu')
    torch.testing.assert_close(e[:,[3,2,1,0]],sub,rtol=0,atol=0)
    torch.testing.assert_close(e[:,:2],e[:,4:],rtol=0,atol=0)
    assert not torch.equal(z,keyed_draws(16,4,['a'],[0],17,'different')[0])
    samples=torch.tensor([[0.,0.],[2.,2.]])
    y=torch.tensor([1.,float('nan')]);mask=torch.tensor([True,False])
    torch.testing.assert_close(energy_score(samples,y,mask),torch.tensor(0.))
    assert ensemble_crps(samples,torch.tensor([1.,1.])).shape==(2,)
    out=gen(z,ctx);energy_score(out,torch.ones(4),torch.ones(4,dtype=torch.bool)).backward()
    assert gen.velocity[-1].weight.grad.abs().sum()>0
    zonly,empty=keyed_draws(8,4,[],[],17,'condition')
    assert zonly.shape==(8,4) and empty.shape==(8,0)


def test_probability_cache_uses_internal_role_only():
    from research.ground_field_v2.v25_probability import probability_gate
    assert probability_gate([-1,-.1],[-.2,-.01],[-.2,-.01],[-.01,-.01,-.01],.90,.0001,.02,True)
    assert not probability_gate([-1,-.1],[-.2,-.01],[-.2,.01],[-.01,-.01,-.01],.90,.0001,.02,True)
    assert not probability_gate([-1,-.1],[-.2,-.01],[-.2,-.01],[-.01,-.01,-.01],.90,.01,.02,True)


def test_internal_ode_selection_and_atomic_evidence(tmp_path):
    from research.ground_field_v2.v25_probability import select_steps,atomic_npz,check_fingerprint
    checks={2:(.3,.2),4:(.1,.1),8:(.001,.001)}
    assert select_steps(checks,.02,.01)==8
    assert select_steps({2:(1,1),4:(1,1),8:(1,1)},.02,.01) is None
    atomic_npz(tmp_path/'out.npz',{'x':np.arange(3)})
    with np.load(tmp_path/'out.npz') as z:np.testing.assert_array_equal(z['x'],np.arange(3))
    check_fingerprint(tmp_path/'contract.json',{'source':'a'})
    with pytest.raises(ValueError):check_fingerprint(tmp_path/'contract.json',{'source':'b'})


def test_completed_campaign_retries_publication_without_training(tmp_path,monkeypatch):
    from research.ground_field_v2 import v25_run as run,v25_probability as prob
    (tmp_path/'completion.json').write_text('{}');calls=[]
    monkeypatch.setattr(run,'EVIDENCE',tmp_path)
    monkeypatch.setattr(run,'prepare',lambda:pytest.fail('Completed campaign restarted'))
    monkeypatch.setattr(prob,'publish_results',lambda:calls.append('publish'))
    monkeypatch.setattr('sys.argv',['v25_run'])
    run.main();assert calls==['publish']


def test_prediction_negativity_includes_unlabelled_coordinates():
    from research.ground_field_v2.v25_probability import negative_rates
    samples=torch.tensor([[5.,-1.],[5.,-1.]])
    overall,dry=negative_rates(samples,torch.tensor([5.,0.]),torch.tensor([True,False]))
    assert float(overall.mean())==.5 and float(dry[0])==0 and torch.isnan(dry[1])


def test_center_integration_reports_each_doubling():
    from research.ground_field_v2.v25_probability import center_estimate
    from gnss_field.ground_field.v25_generation import LatentGenerator
    row={'condition':'fixed','y':torch.zeros(1,3),'context':torch.zeros(1,8),'f':torch.ones(3,4)}
    result=center_estimate(row,LatentGenerator(context_dim=8,rank=4),17,[8,16,32],4,44.,details=True)
    assert result['doubling_counts']==[16,32] and result['doubling_max_mm']==[0.,0.]


def test_nontrivial_st4_and_generator_complete_query_consistency():
    from gnss_field.ground_field.refinement import CalibratedField
    from gnss_field.ground_field.v25_generation import LatentGenerator,keyed_draws
    obs,req=fixture();base=MeteoHybrid(width=32,st4=True).eval()
    with torch.no_grad():
        base.st4_projection.weight.normal_(std=.03);base.meteo_projection[-1].weight.normal_(std=.03)
    net=CalibratedField(base,feature_dim=64,rank=4).eval();net.use_correlation=True
    gen=LatentGenerator(context_dim=32,rank=4)
    with torch.no_grad():gen.velocity[-1].weight.normal_(std=.03)
    encoded=base.station_history(obs)
    context=(base.memory(encoded[:,:,-1],obs.station_mask,obs.geometry)[0]+base.st4_memory(obs,encoded)).mean(1)
    def sample(r):
        p=net(obs,r);z,e=keyed_draws(8,4,r.keys,r.leads.tolist(),17,'fixed')
        return (p.mean.flatten(1)+gen(z,context)@p.factor[0].T+p.diagonal_std*e).reshape(8,len(r.keys),3)
    full=sample(req)
    sub=ForecastRequest(req.geometry[:,[2,0,0]],req.leads,('c','a','a'))
    torch.testing.assert_close(sample(sub),full[:,[2,0,0]],rtol=2e-5,atol=2e-5)
    chunks=[sample(ForecastRequest(req.geometry[:,i:i+1],req.leads,(req.keys[i],))) for i in range(3)]
    torch.testing.assert_close(torch.cat(chunks,1),full,rtol=2e-5,atol=2e-5)
    with pytest.raises(ValueError):sample(ForecastRequest(req.geometry[:,:2],req.leads,('a','a')))


def test_calibration_cache_trace_keeps_labels_and_dates_internal(monkeypatch):
    from research.ground_field_v2 import v25_probability as p
    from types import SimpleNamespace
    calls=[];start=int(np.datetime64('2016-01-01','h').astype('i8'));stop=int(np.datetime64('2019-01-01','h').astype('i8'))
    ds=SimpleNamespace(hours=np.arange(start,stop),geometry={'train_groups':np.arange(20)})
    cfg={'split':{'fit':list(range(10)),'calibration':list(range(10,20))},'internal_calibration':{'fit':list(range(10,16)),'selection':list(range(16,20))}}
    def record(base,ds,issue,context,query,role):
        calls.append((issue,set(context),set(query),role));return {'mask':torch.ones(1,1,dtype=torch.bool)}
    monkeypatch.setattr(p,'record',record)
    for role in ('fit','selection'):
        calls.clear();p.calibration_cache(None,ds,cfg,17,role,8)
        for issue,c,q,r in calls:
            assert r=='train' and issue>=start+167 and issue+6<stop
            assert c<=set(range(10)) and q<=set(cfg['internal_calibration'][role]) and not c&q
