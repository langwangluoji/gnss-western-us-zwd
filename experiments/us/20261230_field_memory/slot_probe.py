"""One-slot development experiment only, two compact neural readers, no official data."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from memory_fields import ART, GROUPS, HERE, PRIOR, file_sha, probe, write

SEED = 271
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Readout(nn.Module):
    """Two time-stamped nodes and a query. Tied prediction for sign reversal."""
    def __init__(self, backbone, width=32):
        super().__init__()
        if backbone not in ("transformer", "graph"):
            raise ValueError(backbone)
        self.backbone = backbone
        self.stem = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
        if backbone == "transformer":
            self.mix = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0.,
                                                   activation="gelu", batch_first=True)
        else:
            self.edge = nn.Sequential(nn.Linear(2*width+2, width), nn.SiLU(),
                                      nn.Linear(width, width))
            self.update = nn.Sequential(nn.Linear(width*2, width), nn.SiLU(),
                                        nn.Linear(width, width))
        self.head = nn.Sequential(nn.Linear(width*2, width), nn.SiLU(), nn.Linear(width, 1))
        self.register_buffer("lags", torch.tensor([1., 0.]))

    def forward(self, values, positions, seen):
        """No other observations, labels or missing values can enter this interface."""
        v = torch.where(seen, values, 0.)
        x = torch.where(seen, positions, 0.)
        lag = self.lags.expand_as(v)
        z = torch.stack([v, x, x.abs(), lag, seen.float(), x*v], -1)
        # Enforce f(-v) = -f(v), a symmetry of both zero-mean synthetic laws.
        z = torch.cat([z, z*z.new_tensor([-1.,1.,1.,1.,1.,-1.])])
        h = self.stem(z)
        if self.backbone == "transformer":
            h = self.mix(h)
        else:
            loc = z[..., [1, 3]]
            msg = self.edge(torch.cat([h, h.flip(1), loc - loc.flip(1)], -1))
            h = h + self.update(torch.cat([h, msg], -1))
        pos, neg = self.head(h.flatten(1)).squeeze(-1).chunk(2)
        return .5*(pos-neg)


def tensors(law, group, n):
    vals, geo = probe(law,group,n)
    return [torch.as_tensor(a, device=DEVICE) for a in (vals, geo)]


def risks(net, values, geo):
    """[path, slot {- or +}, B {off or on}]; no B gives the same early slot."""
    def paired(z):
        ab = torch.stack([z[:,:2], z[:,2:3].expand(-1,2)], dim=2)
        return ab.repeat_interleave(2,dim=1).reshape(-1,2)
    seen = torch.tensor([[1,0],[1,1]], device=geo.device,dtype=torch.bool).repeat(len(geo)*2,1)
    pred = net(paired(values), paired(geo), seen).reshape(-1,2,2)
    return (pred-values[:,3,None,None]).square(), pred


def features(geo):
    """No candidate or later measurements; coordinates of the SCHEDULED station only."""
    x = geo[:,:2]
    b = geo[:,2:].expand_as(x)
    return torch.stack([x.abs(), b.abs(), x*b], -1)


def choose(score, geometry):
    # Equal direct utility of mirror images: pool E over the two orientations.
    # Ties broken by fixed left station ID. P adds half of the expected interaction.
    e, r, d = score.unbind(-1)
    direct = e.mean(1, keepdim=True).expand_as(e)
    return {"E":direct.argmin(1), "R":r.argmin(1), "P":(direct+.5*d).argmin(1),
            "near_B":(geometry[:,:2]-geometry[:,2:]).abs().argmin(1),
            "far_B":(geometry[:,:2]-geometry[:,2:]).abs().argmax(1),
            "E_raw":e.argmin(1)}


def train(law, backbone, steps, check):
    torch.manual_seed(SEED)
    a, g = tensors(law, "train", 1024)
    dev, gd = tensors(law, "cal", 256)
    model = Readout(backbone).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED)
    def batch():
        return torch.randint(len(a),(256,),device=DEVICE,generator=gen)
    def sync():
        if DEVICE == "cuda":
            torch.cuda.synchronize()
    def monitor():
        with torch.no_grad():
            return float(risks(model,dev,gd)[0].mean())*400
    initial = monitor()
    sync()
    start = time.perf_counter()
    for step in range(steps):
        idx = batch()
        opt.zero_grad(set_to_none=True)
        loss = risks(model,a[idx],g[idx])[0].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if step+1==steps*4//5:
            opt.param_groups[0]["lr"] = .0005
    sync()
    readtime = time.perf_counter()-start
    model.eval().requires_grad_(False)
    final = monitor()
    # Counterfactual labels from training data only. Predict centered paired
    # cost differences for direct (E), future total (R), and interaction (P).
    with torch.no_grad():
        err = torch.cat([risks(model,x,y)[0] for x,y in zip(a.split(4096),g.split(4096))])
        u,v = err.unbind(-1)
        labels = torch.stack([u,v,v-u], dim=-1)
        labels = labels - labels.mean(dim=1, keepdim=True)
        feat = features(g)
    actor = nn.Sequential(nn.Linear(3,24),nn.SiLU(),nn.Linear(24,3)).to(DEVICE)
    actopt = torch.optim.AdamW(actor.parameters(),lr=.003)
    sync()
    start = time.perf_counter()
    for _ in range(steps):
        idx = batch()
        scores = actor(feat[idx])
        loss = (scores-labels[idx]).square().mean()
        actopt.zero_grad(set_to_none=True)
        loss.backward()
        actopt.step()
    sync()
    acttime = time.perf_counter()-start
    actor.eval().requires_grad_(False)
    dest = ART/"pilot"/f"{law}_{backbone}_{steps}_{check}.pt"
    dest.parent.mkdir(exist_ok=True, parents=True)
    torch.save({"decoder":model.state_dict(),"scores":actor.state_dict()},dest)
    rows = []
    with torch.no_grad():
        x,geom = tensors(law,check,1024)
        for template, obs, geo in zip(GROUPS[check],x.split(1024),geom.split(1024)):
            err,pred = risks(model,obs,geo)
            scores = actor(features(geo))
            choices = choose(scores, geo)
            # A blind writer sees no hint about which flank will report.
            blind = geo.clone()
            blind[:,2]=0
            choices["P_blind"] = choose(actor(features(blind)),blind)["P"]
            idx = torch.arange(len(obs),device=DEVICE)
            for name,j in choices.items():
                residual = 20*(pred[idx,j]-obs[:,3:4])
                r0,r1 = residual.square().mean(0).tolist()
                ab = residual[:,1].abs()
                rows.append([law, backbone,template, name, float((j==choices["near_B"]).float().mean()),
                             r0, r1,r0-r1,float(ab.mean()),float(residual[:,1].mean()),
                             float(ab.quantile(.9)),float(ab.quantile(.95))])
    return rows,dict(law=law,readout=backbone,model_parameters=sum(t.numel() for t in model.parameters()),
                      actor_parameters=sum(t.numel() for t in actor.parameters()),steps_each=steps,
                      reader_seconds=readtime, actor_seconds=acttime,cal_start_mse=initial,cal_final_mse=final,
                      weights=file_sha(dest))


def summarize(rows):
    import pandas as pd
    frame = pd.DataFrame(rows,columns="law model template policy near_rate no_B with_B gain mae bias p90 p95".split())
    stats = []
    for (law,model), sub in frame.groupby(["law","model"]):
        p = sub[sub.policy=="P"].set_index("template")
        for comp in ("E","R","E_raw","P_blind","far_B","near_B"):
            other = sub[sub.policy==comp].set_index("template")
            d = p[["no_B","with_B","gain"]]-other[["no_B","with_B","gain"]]
            stats.append(dict(law=law,model=model,contrast="P-"+comp,
                              P_near=p.near_rate.mean(),P_mse=p.with_B.mean(),control_mse=other.with_B.mean(),
                              delta_no_B=d.no_B.mean(),delta_B=d.with_B.mean(),D=d.gain.mean()))
    return frame,pd.DataFrame(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    smoke = parser.parse_args().smoke
    steps,group = (3,"cal") if smoke else (1000,"pilot")
    torch.use_deterministic_algorithms(True)
    out = ART/"smoke" if smoke else HERE/"pilot"
    out.mkdir(exist_ok=True,parents=True)
    if not smoke and (out/"run.json").exists():
        raise FileExistsError("Locked pilot results. Use a fresh checkout for regeneration.")
    payload = {"source":{p.name:file_sha(p) for p in
               [Path(__file__), HERE/"activation.json",HERE/"memory_fields.py",PRIOR/"world.py"]},
               "seed":SEED,"framework":str(torch.__version__),
               "device":torch.cuda.get_device_name() if DEVICE=="cuda" else DEVICE,
               "episode_counts":{"train":65536,"calibration":4096,"pilot":49152},
               "roles":"isolated two-candidate geometry-only pilot; no formal fitting",
               "fits":[]}
    results=[]
    for field in ("M","G"):
        for arch in ("transformer","graph"):
            rows,log = train(field,arch,steps,group)
            print(log,flush=True)
            results.extend(rows)
            payload["fits"].append(log)
    units,table = summarize(results)
    for name, data in (("readout_units",units),("readout_effects",table)):
        data.to_csv(out/(name+".csv"),index=False,float_format="%.10g")
    write(out/"run.json",payload)
    print(table.to_string(index=False))
