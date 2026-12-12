"""Frozen GNSS diagnostics. Run from repository root with numpy and pandas."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

G = Path('artifacts/ground_field_v2')
OUT = Path('experiments/us/20261212_gnss_field_diagnostics')
sources = {}


def checked(path, expected=None):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if expected and digest != expected:
        raise ValueError(path)
    sources[path.as_posix()] = digest
    return path


def rms(x):
    return np.sqrt(np.nanmean(np.square(x), dtype='f8'))


def sign_score(x, y):
    return np.mean(np.sign(x) == np.sign(y)) if len(x) else np.nan


def evolution(row, m, y):
    # m[6+t] is issued at t. Only same-year trajectories.
    cur, fut = m[6:-6, :, 0], m[6:-6, :, 6]
    dy = y[6:] - y[:-6]
    change = fut - cur
    valid = np.isfinite(dy)
    for key, mask in [('all', valid), ('wet', dy > 15), ('dry', dy < -15)]:
        z = dy[mask]
        out = change[mask]
        active = abs(z) > 5
        yield dict(row, event=key, count=len(z), direction_n=active.sum(),
                   direction=sign_score(out[active], z[active]),
                   mean_change=z.mean(), predicted_change=out.mean(),
                   change_rmse=rms(out-z), zero_rmse=rms(z),
                   f6=rms((fut-y[6:])[mask]), persist=rms((cur-y[6:])[mask]))


def spatial(row, m, y, a, b, dist, scores):
    for lo, hi in [(0,10),(10,25),(25,50),(0,50),(50,150),(150,300),(300,np.inf)]:
        idx = np.flatnonzero((dist >= lo) & (dist < hi))
        i, j = a[idx], b[idx]
        truth = y[:, i] - y[:, j]
        valid = np.isfinite(truth)
        if not valid.any():
            continue
        active = abs(truth) > 5
        pred = {}
        for h in (0,6):
            v = m[6-h:6-h+len(y), :, h]
            pred[h] = v[:, i] - v[:, j]
        dy = truth[6:] - truth[:-6]
        dp = pred[6][6:] - pred[0][:-6]
        for h in (0,6):
            result = dict(row, band=f'{lo}-{hi}', lead=h, pairs=valid.any(0).sum(),
                          hours=valid.sum(), sign_n=active.sum(),
                          sign=sign_score(pred[h][active],truth[active]),
                          difference_rmse=rms(pred[h]-truth), zero_rmse=rms(truth),
                          change_rmse=rms(dp-dy), unchanged_rmse=rms(dy))
            for mode, (s,c) in scores.items():
                assert c[idx,h].sum() == valid.sum()
                result[mode] = s[idx,h].sum()/valid.sum()
            yield result


def run():
    events, pairs, tails = [], [], []
    geo = np.load(checked(G/'data_v1/geometry.npz'))
    for year, folder in [(2019,'20261211_ground_field_v2_rolling_2019'),
                         (2020,'20261211_ground_field_v2_final_e5_rolling')]:
        ref = json.loads(checked(OUT.parent/folder/'summary.json').read_bytes())['layouts']
        y = (np.load(checked(G/'data_v1/dev.npy'),mmap_mode='r')[-8760:,:,0] if year == 2019
             else np.load(checked(G/'data_terminal_2020_zeroretrain/test_2020_targets.npy'))[:,:,0])
        xy = geo['dev' if year == 2019 else 'test'][:,:2]
        assert len(ref) == 9
        for key, summary in ref.items():
            print(year,key,flush=True)
            base = G/f'rolling_audit_{year}'/key
            receipt = json.loads(checked(base/'complete.json').read_bytes())
            a,b = (np.array(receipt['pair_'+s]) for s in 'ab')
            dist = np.linalg.norm(xy[a]-xy[b],axis=1)*1000
            assert np.array_equal(np.digitize(dist,[50,150,300]),receipt['pair_strata'])
            z = np.load(checked(base/receipt['probability_checkpoint'],receipt['probability_sha256']))
            for seed in [17,42]:
                name = f'v24_hybrid_{seed}'
                ci = summary['probability_paired_intervals'][name]
                scores = {mode:tuple(z[f'{name}_{mode}__pair_{f}'] for f in ['sum','count'])
                          for mode in ('rank64','diagonal')}
                models = [(name,base)]
                if year == 2020:
                    models.append((f'xgb_zwd_{seed}',G/'publication_package1/evaluation2020'/key))
                for model, path in models:
                    row = dict(year=year,layout=key,density=int(key[-1])*10,seed=seed,model=model[:-3])
                    file = model+'.npy'
                    hashes = json.loads(checked(path/'complete.json').read_bytes())['files']
                    m = np.load(checked(path/file,hashes[file]),mmap_mode='r')
                    assert m.shape == (len(y)+6,y.shape[1],7) and np.isfinite(m).all()
                    events.extend(evolution(row,m,y))
                    err = m[:-6,:,6]-y
                    e = abs(err[np.isfinite(err)])
                    tail = dict(row,p95=np.quantile(e,.95),p99=np.quantile(e,.99),over30=np.mean(e>30))
                    tails.append(tail)
                    if model == name:
                        assert np.isclose(tail['p95'],summary['means'][name]['leads']['6']['p95_mm'])
                        pr = summary['probability'][name+'_rank64']['by_lead']['6']
                        tail.update(coverage=pr['intervals']['0.9']['coverage'],
                                    time_upper=ci['time']['time_ci95'][6][1][1],
                                    space_upper=ci['F6_pair_spatial_sensitivity_ci95'][0][1])
                        rows = list(spatial(row,m,y,a,b,dist,scores))
                        near = next(r for r in rows if r['band']=='0-50' and r['lead']==6)
                        assert np.isclose(near['rank64'],pr['pair_CRPS_mm']['0'])
                        pairs.extend(rows)
            z.close()
    for name, rows in [('events',events),('pairs',pairs),('tails',tails)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.9g')
    (OUT/'sources.json').write_text(json.dumps(sources,indent=2),encoding='utf8')


if __name__ == '__main__':
    run()
