"""Disposable real-data probability plumbing check; never a convergence experiment."""
import copy
import time
import numpy as np
import torch
from gnss_field.ground_field.refinement import CalibratedField
from gnss_field.ground_field.v25_generation import LatentGenerator
from research.ground_field_v2 import v25_run as run,v25_probability as prob


def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ds,cfg=run.prepare();cfg=copy.deepcopy(cfg)
    cfg['origins']=np.asarray(cfg['origins'])[np.linspace(0,len(cfg['origins'])-1,3,dtype=int)].tolist()
    cfg['probability_protocol'].update(scale_updates=1,correlation_updates=1,generator_updates=2,generator_min_updates=1,eval_every=1,train_members=4,eval_members=8,mean_samples=[16,32])
    root=run.ROOT/'artifacts/ground_field_v2/v25_engineering_smoke_reviewed';root.mkdir(parents=True,exist_ok=True)
    prob.OUT=root;prob.EVIDENCE=root/'evidence';checks=[]
    for seed in cfg['seeds']:
        folder=root/'probability'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
        base=run.engine.build(ds,cfg,'tp',seed)
        net=CalibratedField(base,rank=64).to(ds.device)
        train=prob.calibration_cache(base,ds,cfg,seed,'fit',4);valid=prob.calibration_cache(base,ds,cfg,seed,'selection',2)
        prob.optimize_head(net,train,valid,cfg,folder,'scale');net.freeze_scale();net.use_correlation=True
        prob.optimize_head(net,train,valid,cfg,folder,'correlation')
        for p in net.parameters():p.requires_grad_(False)
        prob.prepare_distribution(net,train);prob.prepare_distribution(net,valid)
        gen=LatentGenerator().to(ds.device)
        prob.optimize_generator(gen,train,valid,cfg,folder,seed)
        # Exercise checkpoint restoration rather than silently restarting.
        prob.optimize_generator(gen,train,valid,cfg,folder,seed)
        checks.append(prob.numerical_checks(gen,valid,ds,cfg,seed))
        prob.continuity_scan(net,gen,base,ds,cfg,seed,checks[-1]['selected_steps'])
        prob.evaluate_probability(net,gen,base,ds,cfg,seed,folder,checks[-1]['selected_steps'])
        meanfolder=root/'mean'/f'tp_{seed}';meanfolder.mkdir(parents=True,exist_ok=True)
        torch.save({'model':base.state_dict()},meanfolder/'best.pt')
        run.engine.write(meanfolder/'complete.json',{'scope':'disposable engineering weights'})
        with np.load(folder/'evaluation.npz') as z:
            prob.atomic_npz(meanfolder/'mean_evaluation.npz',{'errors':z['rank64_mean_error'],'mask':z['rank64_mask'],'origins':z['origins'],'layouts':z['layouts']})
    prob.compare_probability(ds,cfg,checks)
    from research.ground_field_v2 import v24_evaluate as audit,v22_evaluate as ev
    ev.OUT=root;audit.EVIDENCE=root/'evidence'
    audit.diagnostics(ds,cfg,'tp')
    prob.stress_diagnostic(ds,cfg,{'winner':'tp','winner_root':str(root)})
    run.engine.write(run.EVIDENCE/'pipeline_smoke.json',{'passed':True,'completed_unix':time.time(),
        'scope':'Random mean weights; real 2016-2018 internal fit/selection and 3 real 2019 origins x9 layouts x2 seeds; 1 scale/correlation update,2 generator updates plus resume. Plumbing only; no smoke weights reused.'})


if __name__=='__main__':main()
