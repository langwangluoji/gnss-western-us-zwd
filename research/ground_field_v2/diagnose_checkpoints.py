"""Read-only tracing of the four pilot checkpoints on their original 2019 keys. Run from repository root."""
from pathlib import Path
import json,math,torch,numpy as np
from gnss_field.ground_field.data import FieldDataset
from research.ground_field_v2.run import model
ROOT=Path.cwd();ds=FieldDataset(ROOT/'artifacts/ground_field_v2/data_v1','cuda');torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
layout=json.loads((ds.path/'layouts.json').read_text());c=layout['20261210_0.2'];q=np.arange(len(ds.geometry['dev']));results={}
for op in ('point','latent'):
 for seed in (17,42):
  name=f'{op}_{seed}';folder=ROOT/'artifacts/ground_field_v2/pilot_v1'/name;cfg=json.loads((folder/'run_config.json').read_text());net=model(ds,op);net.load_state_dict(torch.load(folder/'last.pt',weights_only=True,map_location='cuda')['model']);net.eval()
  att=net.decode if op=='point' else net.aggregate;null=[]
  def before(module,args,kwargs):kwargs['need_weights']=True;kwargs['average_attn_weights']=False;return args,kwargs
  def after(module,args,output):null.append(output[1][...,-1].detach().mean().item())
  h1=att.attention.register_forward_pre_hook(before,with_kwargs=True);h2=att.attention.register_forward_hook(after)
  diag=[];factor=[];marginal=[]
  with torch.no_grad():
   for issue in cfg['evaluation_origins']:
    obs,req,y,mask=ds.batch(issue,c,q,'dev');p=net(obs,req);valid=mask.flatten(1);d2=(p.diagonal_std*ds.std[0])**2;f2=(p.factor*ds.std[0]).square().sum(-1)
    diag.extend(d2[valid].cpu().tolist());factor.extend(f2[valid].cpu().tolist());marginal.extend((d2+f2)[valid].sqrt().cpu().tolist())
  h1.remove();h2.remove()
  a=float(torch.nn.functional.softplus(att.distance_scale).detach());results[name]={'distance_coefficient_Mm_minus2':a,'geometric_bias_at_100km':-.01*a,'equivalent_gaussian_radius_km':1000/math.sqrt(2*a),'null_attention_mean':float(np.mean(null)),'null_attention_max_origin_mean':float(np.max(null)),'diagonal_rms_std_mm':math.sqrt(np.mean(diag)),'factor_rms_std_mm':math.sqrt(np.mean(factor)),'factor_share_total_variance':float(np.sum(factor)/(np.sum(diag)+np.sum(factor))),'mean_marginal_std_mm':float(np.mean(marginal)),'scale_head_bias':float(net.scale_head.bias[0].detach())}
(ROOT/'artifacts/ground_field_v2/diagnosis_v1').mkdir(parents=True,exist_ok=True)
print(json.dumps(results,indent=2));(ROOT/'artifacts/ground_field_v2/diagnosis_v1/checkpoint_diagnostics.json').write_text(json.dumps(results,indent=2)+'\n')
