"""Bounded FP32 local training with explicit activation and finite-gradient checks."""
import time
import torch
from .model import gaussian_nll,unique_supervision


def validate_activation(config):
    required=('gpu_hours','updates','candidate_limit','minimum_effect','noninferiority_margin','optimizer','warmup','loss_weights')
    if not config.get('authorized') or any(config.get(k) is None for k in required):raise ValueError('A complete authorized local activation is required')
    if config['gpu_hours']<=0 or config['updates']<=0 or config['candidate_limit']<=0:raise ValueError('Budget must be positive')
    if config['candidate_limit']<4:raise ValueError('Activation must cover the four planned runs')
    if config.get('evaluation_year')!=2019:raise ValueError('Pilot permits 2019 development only')


def optimization_step(model,optimizer,batch,nll_weight):
    model.train();optimizer.zero_grad(set_to_none=True)
    obs,req,y,mask=batch;prediction=model(obs,req)
    if not mask.any():raise ValueError('No valid target labels')
    ix,unique_y,unique_mask=unique_supervision(y.flatten(1),mask.flatten(1),prediction.inverse)
    unique_mu=prediction.mean.flatten(1)[:,ix]
    mse=(unique_mu[unique_mask]-unique_y[unique_mask]).square().mean()
    nll=gaussian_nll(prediction.mean.flatten(1),prediction.factor,prediction.diagonal_std,y.flatten(1),mask.flatten(1),inverse=prediction.inverse) if nll_weight else mse.detach()*0
    loss=mse+nll_weight*nll
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    return {'loss':float(loss.detach()),'mse':float(mse.detach()),'nll':float(nll.detach()),'gradient_norm':float(norm)}


def bounded_updates(model,optimizer,draw,updates,warmup,nll_weight,seconds):
    start=time.monotonic();actual=0;draws=0
    while actual<updates and time.monotonic()-start<seconds:
        batch,issue=draw();draws+=1
        if draws>max(100,updates*20):raise ValueError('Too few valid targets for the requested pilot')
        if not batch[3].any():continue
        record=optimization_step(model,optimizer,batch,0. if actual<warmup else nll_weight)
        actual+=1;record.update(step=actual,draws=draws,issue_hour=issue,elapsed_seconds=time.monotonic()-start)
        yield record
