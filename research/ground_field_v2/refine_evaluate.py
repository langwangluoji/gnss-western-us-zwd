"""Paired development probability evaluation; never opens terminal-year data."""
import json
import math
import numpy as np
import torch
from research.ground_field_v2.refine import (
    OUT, EVIDENCE, load, build, population, pairs, CalibratedField, write, crps, gaussian_nll,
)
from gnss_field.ground_field.statistics import calendar_block_weights


def interval(values):
    values = np.asarray(values)
    return {'low': float(np.nanquantile(values, .025)), 'high': float(np.nanquantile(values, .975))}


def pair_average(values, strata, weights=None):
    # values: layout, origin, pair; equal layouts, then equal distance strata/pairs.
    valid = np.isfinite(values)
    weights = np.ones(values.shape[1]) if weights is None else weights
    count = (valid * weights[None, :, None]).sum(1)
    avg = (np.nan_to_num(values) * weights[None, :, None]).sum(1) / np.maximum(count, 1)
    avg[count == 0] = np.nan
    return float(np.nanmean([np.nanmean(avg[:, strata == k]) for k in np.unique(strata)]))


def probability(net, ds, cfg, folder):
    if (folder/'probability.json').exists(): return
    origins, keys = population(cfg, True)
    query = np.arange(len(ds.geometry['dev']))
    a, b, strata = pairs(ds)
    std = float(ds.std[0]); records = {}; pair_arrays = {}; inc_arrays = {}
    old = np.load(OUT/'mean'/folder.name/'mean_evaluation.npz')
    old_errors, old_mask = old['errors'], old['mask']
    net.eval()
    with torch.no_grad():
        for li, key in enumerate(keys):
            rows = {mode: [] for mode in ('diagonal', 'correlated')}
            pp = {mode: [] for mode in rows}; ii = {mode: [] for mode in rows}
            for oi, issue in enumerate(origins):
                obs, req, y, mask = ds.batch(int(issue), cfg['split']['layouts'][key], query, 'dev')
                base = net.mean_model(obs, req)
                err = ((base.mean-y)*std)[0].cpu().numpy(); valid = mask[0].cpu().numpy()
                np.testing.assert_allclose(err, old_errors[li, oi], atol=1e-4, rtol=1e-5)
                np.testing.assert_array_equal(valid, old_mask[li, oi])
                marginal = None
                for mode in rows:
                    net.use_correlation = mode == 'correlated'
                    f, d = net.distribution(base.features)
                    ff = f[0].cpu().numpy().reshape(len(query), 7, -1)*std
                    dd = d[0].cpu().numpy().reshape(len(query), 7)*std
                    var = (ff*ff).sum(-1)+dd*dd; sigma = np.sqrt(var)
                    if marginal is None: marginal = var
                    else: np.testing.assert_allclose(var, marginal, rtol=2e-5, atol=1e-4)
                    pv = ((ff[a, 6]-ff[b, 6])**2).sum(-1)+dd[a, 6]**2+dd[b, 6]**2
                    ps = crps(err[a, 6]-err[b, 6], np.sqrt(pv))
                    pp[mode].append(np.where(valid[a, 6]&valid[b, 6], ps, np.nan))
                    iv = ((ff[:, 1:]-ff[:, :-1])**2).sum(-1)+dd[:, 1:]**2+dd[:, :-1]**2
                    inc = crps(err[:, 1:]-err[:, :-1], np.sqrt(iv))
                    ii[mode].append(np.where(valid[:, 1:]&valid[:, :-1], inc, np.nan))
                    nll = float(gaussian_nll(base.mean.flatten(1), f, d, y.flatten(1), mask.flatten(1)))+math.log(std)
                    row = {'joint_nll_per_coordinate': nll}
                    for h in (0, 6):
                        v = valid[:, h]; e = err[v, h]; s = sigma[v, h]
                        row[str(h)] = {'crps_sum': float(crps(e, s).sum()), 'covered': int((np.abs(e)<=1.644853627*s).sum()), 'width_sum': float((2*1.644853627*s).sum()), 'count': int(v.sum())}
                    rows[mode].append(row)
            records[key] = {}
            for mode in rows:
                r = {'joint_nll_per_coordinate': float(np.mean([x['joint_nll_per_coordinate'] for x in rows[mode]]))}
                for h in ('0', '6'):
                    count = sum(x[h]['count'] for x in rows[mode])
                    r[h] = {'valid_keys': count, **{out: sum(x[h][field] for x in rows[mode])/max(count, 1) for out, field in [('crps_mm','crps_sum'),('coverage90','covered'),('width90_mm','width_sum')]}}
                r['pair_F6_crps_mm'] = pair_average(np.array(pp[mode])[None], strata)
                r['hourly_increment_crps_mm'] = float(np.nanmean(ii[mode]))
                records[key][mode] = r
                pair_arrays.setdefault(mode, []).append(pp[mode]); inc_arrays.setdefault(mode, []).append(ii[mode])
    np.savez_compressed(folder/'probability.npz', **{k:np.array(v) for k,v in pair_arrays.items()}, origins=origins, layouts=np.array(keys), strata=strata, pair_a=a, pair_b=b,
                        **{k+'_increments':np.array(v) for k,v in inc_arrays.items()})
    write(folder/'probability.json', {'same_mean_and_marginal_variance_verified':True, 'by_layout':records})


def macro(errors, mask, weights):
    # layout, origin, station. Bootstrap synchronizes all layouts, stations, seeds.
    counts = np.einsum('lot,ro->rlt', mask.astype(float), weights)
    sums = np.einsum('lot,ro->rlt', np.where(mask, errors**2, 0), weights)
    score = np.sqrt(sums/np.maximum(counts, 1)); score[counts == 0] = np.nan
    return np.nanmean(score, axis=(1,2))


def summarize(cfg):
    baselines = np.load(OUT/'baselines/evaluation.npz')
    keys = baselines['layouts']; primary = np.array([str(k).endswith('_0.2') for k in keys])
    origins = baselines['origins']; w = calendar_block_weights(origins, 2000, 7, 20261209)
    # Point estimate first; bootstrap uses the identical nonlinear station macro metric.
    weights = np.concatenate([np.ones((1,len(origins))),w],axis=0)
    result = {'scope':'2019 development; selection-exposed; sparse 180 origins, not full-year hourly evaluation', 'bootstrap':'2000 synchronized circular seven-calendar-day blocks; 95% percentile interval', 'primary_density':.2, 'mean':{}, 'probability':{}}
    for name in ('idw','height_idw','climatology'):
        result['mean'][name] = {str(h):float(macro(baselines[name][primary,...,h],baselines['mask'][primary,...,h],weights[:1])[0]) for h in (0,6)}
    scores = {}; seed_scores = {}
    for arm in ('point_local','latent_local','point_physical'):
        seeds = []; probs = []; each_seed = {}; seed_scores[arm] = {}
        for seed in cfg['seeds']:
            folder = OUT/'mean'/f'{arm}_{seed}'
            if not (folder/'complete.json').exists(): continue
            arr = np.load(folder/'mean_evaluation.npz')
            np.testing.assert_array_equal(arr['mask'],baselines['mask'])
            sc = {str(h):macro(arr['errors'][primary,...,h],arr['mask'][primary,...,h],weights) for h in (0,6)}
            seeds.append(sc); each_seed[str(seed)]={h:float(v[0]) for h,v in sc.items()}
            seed_scores[arm][seed]=sc
            pf = OUT/'calibration'/f'{arm}_{seed}'/'probability.npz'
            if pf.exists():
                p = np.load(pf); delta = []
                np.testing.assert_array_equal(p['origins'],origins);np.testing.assert_array_equal(p['layouts'],keys)
                correlated=p['correlated'][primary];diagonal=p['diagonal'][primary];strata=p['strata']
                for ww in weights:
                    delta.append(pair_average(correlated,strata,ww)-pair_average(diagonal,strata,ww))
                probs.append(delta)
        if not seeds:continue
        scores[arm] = {h:np.mean([s[h] for s in seeds],axis=0) for h in ('0','6')}
        result['mean'][arm]={'seed_metrics':each_seed}
        for h in ('0','6'):
            baseline = macro(baselines['height_idw'][primary,...,int(h)],baselines['mask'][primary,...,int(h)],weights)
            delta = scores[arm][h]-baseline
            result['mean'][arm][h]={'station_macro_rmse_mm':float(scores[arm][h][0]), 'delta_vs_height_idw_mm':float(delta[0]), 'delta_ci95':interval(delta[1:])}
        if probs:
            delta = np.mean(probs,axis=0)
            result['probability'][arm]={'seeds':len(probs),'correlated_minus_diagonal_pair_F6_crps_mm':float(delta[0]),'ci95':interval(delta[1:])}
    result['paired_architecture']={}
    for arm in ('latent_local','point_physical'):
        if arm in scores and 'point_local' in scores:
            common=sorted(set(seed_scores[arm])&set(seed_scores['point_local']))
            if not common:continue
            differences={h:np.mean([seed_scores[arm][s][h]-seed_scores['point_local'][s][h] for s in common],axis=0) for h in ('0','6')}
            result['paired_architecture'][arm+'_minus_point_local']={'paired_seeds':common,**{h:{'delta_mm':float(differences[h][0]),'ci95':interval(differences[h][1:])} for h in ('0','6')}}
    write(EVIDENCE/'summary.json',result)


def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ds,cfg=load()
    for arm in ('point_local','latent_local','point_physical'):
        for seed in cfg['seeds']:
            folder=OUT/'calibration'/f'{arm}_{seed}'
            if not (folder/'complete.json').exists():continue
            net=CalibratedField(build(ds,arm,seed)).to(ds.device)
            state=torch.load(folder/'best.pt',map_location=ds.device,weights_only=True);net.load_state_dict(state['model'])
            probability(net,ds,cfg,folder)
            print(json.dumps({'evaluated':folder.name}),flush=True)
    summarize(cfg)


if __name__=='__main__':main()
