"""Serial paired runs, atomically saved every 500 steps with resumable states."""
import argparse
import hashlib
import json
import os
import subprocess
import time
import numpy as np
import torch as t
from line_model import HERE, OUT, CFG, LagBank, simulate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(data, path):
    tmp = path.with_suffix(".part")
    if path.suffix == ".pt":
        t.save(data,tmp)
    else:
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(tmp,path)


def cool():
    while True:
        temp = int(subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu",
                                             "--format=csv,noheader,nounits"]).splitlines()[0])
        if temp<85:
            return temp
        time.sleep(45)


def run(arm,k,seed,until):
    tag = f"{arm}{k}_{seed}"
    folder = OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    job = dict(arm=arm,k=k,seed=seed,torch=str(t.__version__),
               gpu=t.cuda.get_device_name(0),inputs={f:digest(HERE/f) for f in
               ["line_design.json","protocol.json","line_model.py","line_train.py"]})
    ck = folder/"last.pt"
    if ck.exists():
        resume = t.load(ck,weights_only=True,map_location="cpu")
        assert resume["job"]==job, "Changed inputs for "+tag
        if resume["step"]>=until and (folder/"receipt.json").exists():
            return
    else:
        resume = None
    t.manual_seed(seed)
    net = LagBank(arm,k).cuda()
    opt = t.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                        lr=.01,weight_decay=.0001,fused=True)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["steps"],eta_min=.001)
    log = []
    if resume:
        net.load_state_dict(resume["weights"])
        opt.load_state_dict(resume["opt"])
        schedule.load_state_dict(resume["schedule"])
        log = resume["log"]
    begin = len(log)*500
    t.cuda.reset_peak_memory_stats()
    xval,yval,_ = simulate(np.random.default_rng(60119),1024,"train")
    val = t.as_tensor(xval,device="cuda")
    target = t.as_tensor(yval,device="cuda")
    for start in range(begin,until,500):
        temp = cool()
        tic = time.perf_counter()
        rng = np.random.default_rng([472930,seed,start])
        x,y,_ = simulate(rng,500*CFG["batch"],"train")
        xs,ys = [t.as_tensor(a,device="cuda").unflatten(0,(500,-1)) for a in (x,y)]
        loss_log = t.empty(500,device="cuda")
        for i in range(500):
            opt.zero_grad(set_to_none=True)
            err = (net(xs[i])-ys[i]).square()
            loss = .5*(err[:,0].mean()+err.mean())
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            schedule.step()
            loss_log[i] = loss.detach()
        with t.no_grad():
            dev = float((net(val)-target).square().mean())
        assert np.isfinite(dev) and t.isfinite(loss_log).all() and dev<10, (job,dev)
        row = dict(step=start+500,seconds=round(time.perf_counter()-tic,4),
                   train=float(loss_log.mean()),monitor=dev,temperature_start=temp,
                   peak_MiB=t.cuda.max_memory_allocated()/2**20)
        log.append(row)
        print(tag,row,flush=True)
        save(dict(step=start+500,job=job,log=log,weights=net.state_dict(),
                  opt=opt.state_dict(),schedule=schedule.state_dict()),ck)
        save(dict(**job,history=log,step=start+500,checkpoint=digest(ck)),folder/"receipt.json")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--until",type=int,choices=(500,5000),default=5000)
    p.add_argument("--only",default="")
    args = p.parse_args()
    t.set_num_threads(1)
    for seed in CFG["seed"]:
        for k in CFG["K"]:
            for arm in CFG["arms"]:
                if not args.only or args.only==f"{arm}{k}_{seed}":
                    run(arm,k,seed,args.until)
