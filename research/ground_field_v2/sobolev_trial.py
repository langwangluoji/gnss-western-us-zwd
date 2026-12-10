"""Finite seed-17 S1a engineering pilot; never activates the full v2.3 queue."""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.sobolev import pair_difference_loss
from gnss_field.ground_field.v22 import hole_context
from research.ground_field_v2 import v22_run as old

OUT = old.ROOT / 'artifacts/ground_field_v2/refinement_v3_sobolev/pilot'
EVIDENCE = old.ROOT / 'experiments/us/20261210_ground_field_v23_pilot'
UPDATES = 500


def validate_existing_contract(path, contract):
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError('Pilot contract mismatch; preserve existing evidence')


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    ds, cfg = old.load()
    path = old.OUT / 'samples_17.npz'
    with np.load(path) as f:
        samples = {k: f[k][:UPDATES * 2] for k in f.files}
    evaluation = dict(cfg)
    # Fixed, evenly spread subset of existing 2019 origins; no selection/retries.
    evaluation['monitor_indices'] = np.linspace(0, len(cfg['origins'])-1, 12, dtype=int).tolist()
    contract = {'purpose': 'engineering pilot, not convergence or mechanism selection',
                'seed': 17, 'updates': UPDATES, 'microbatches': 2, 'spatial_weight': .25,
                'training': '2016-2018 fit stations only', 'evaluation': '2019,12 origins,3 fixed 20% layouts',
                'test_and_2020': 'locked', 'initialization': 'identical random initialization',
                'schedule_sha256': sha(path), 'protocol_sha256': sha(old.OUT/'protocol.json'),
                'normalization': cfg['normalization'], 'temporal_loss': False,
                'learning_rate_schedule': 'v2.2 cosine horizon 16000; pilot stops at 500',
                'source_hashes': {str(p.relative_to(old.ROOT)): sha(p) for p in
                                  [Path(__file__), old.ROOT/'src/gnss_field/ground_field/sobolev.py']}}
    validate_existing_contract(EVIDENCE/'activation.json', contract)
    old.write(EVIDENCE/'activation.json', contract)
    results = {}
    for arm, weight in [('hole_ctrl', 0.), ('s1a', .25)]:
        folder = OUT/arm
        folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            results[arm] = json.loads((folder/'complete.json').read_text())
            if results[arm]['checkpoint_sha256'] != sha(folder/'last.pt'):
                raise ValueError('Completed pilot checkpoint hash mismatch')
            continue
        net = old.build(ds, cfg, 'hole', 17)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['learning_rate'], weight_decay=.01)
        first = 0
        elapsed = 0.
        if (folder/'last.pt').exists():
            state = torch.load(folder/'last.pt', weights_only=True, map_location='cuda')
            if state['contract'] != contract: raise ValueError('Pilot resume contract mismatch')
            net.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
            first = state['step']; elapsed = state['seconds']
            torch.set_rng_state(state['rng'].cpu()); torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for step in range(first, UPDATES):
            net.train(); opt.zero_grad(set_to_none=True)
            lr = cfg['learning_rate'] * min((step+1)/cfg['warmup'], 1) * (.05+.95*.5*(1+math.cos(math.pi*step/16000)))
            for group in opt.param_groups: group['lr'] = lr
            losses = []
            for micro in range(2):
                ix = step*2+micro
                c = np.flatnonzero(samples['context'][ix]); q = samples['query'][ix]
                assert set(q).issubset(cfg['split']['fit'])
                assert set(c).issubset(cfg['split']['fit'])
                rng = np.random.default_rng(1700000+ix)
                if rng.random() < .3:
                    c, _ = hole_context(c, ds.geometry['train'], ds.geometry['train'][q[[int(rng.integers(len(q)))]]], 100.)
                obs, req, y, mask = ds.batch(int(samples['issues'][ix]), c, q)
                if not mask.any(): continue
                p = net(obs, req).mean
                mse = (p[mask]-y[mask]).square().mean()
                pair = pair_difference_loss(p, y, mask, req.geometry)
                loss = mse + weight*pair
                if not torch.isfinite(loss): raise FloatingPointError('Pilot loss')
                (loss/2).backward()
                losses.append([float(mse.detach()), float(pair.detach())])
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if (step+1) % 100 == 0:
                torch.cuda.synchronize()
                record = {'arm': arm, 'step': step+1, 'mse_pair': np.mean(losses, axis=0).tolist(),
                          'seconds': elapsed+time.monotonic()-started}
                print(json.dumps(record), flush=True)
                with (folder/'training.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
                state = {'model': net.state_dict(), 'optimizer': opt.state_dict(), 'step': step+1,
                         'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
                         'contract': contract, 'seconds': record['seconds']}
                torch.save(state, folder/'last.tmp'); (folder/'last.tmp').replace(folder/'last.pt')
        report = old.evaluate(net, ds, evaluation)
        result = {'status': 'PILOT_COMPLETE', 'updates': UPDATES, 'evaluation': report,
                  'seconds_training_and_evaluation': elapsed+time.monotonic()-started,
                  'peak_allocated_training_and_evaluation_MB': torch.cuda.max_memory_allocated()/2**20,
                  'checkpoint_sha256': sha(folder/'last.pt')}
        old.write(folder/'complete.json', result); results[arm] = result
        del net, opt
        torch.cuda.empty_cache()
    old.write(EVIDENCE/'results.json', results)
    print('PILOT_COMPLETE', flush=True)


if __name__ == '__main__': main()
