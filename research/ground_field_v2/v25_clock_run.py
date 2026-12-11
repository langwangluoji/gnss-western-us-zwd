"""Controlled single-variable ablation: v2.5 tp + query_clock (+512 params)."""
import argparse
import copy
import json
import msvcrt
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.model import ForecastRequest
from gnss_field.ground_field.refinement import CalibratedField
from gnss_field.ground_field.sobolev import mean_objective
from gnss_field.ground_field.statistics import calendar_block_weights
from gnss_field.ground_field.v25 import MeteoDataset
from gnss_field.ground_field.v25_generation import energy_score, ensemble_crps, keyed_draws
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.refine import population
from research.ground_field_v2.refine_evaluate import macro
from research.ground_field_v2.sobolev_trial import validate_existing_contract
from research.ground_field_v2.v24_evaluate import decision, development_units, spatial_scores

ROOT = engine.ROOT
V25_OUT = ROOT / 'artifacts/ground_field_v2/refinement_v5_meteo_st_gen'
OUT = ROOT / 'artifacts/ground_field_v2/refinement_v5_tp_clock'
EVIDENCE = ROOT / 'experiments/us/20261211_ground_field_v25_tp_clock'


def prepare(device='cuda'):
    cfg = copy.deepcopy(json.loads((V25_OUT / 'protocol.json').read_text(encoding='utf8')))
    stats = cfg['meteo_normalization']
    cfg.update(
        version='2.5-clock',
        arms={'tp_clock': {'operator': 'hybrid', 'meteo': True, 'query_clock': True}},
        hole_arms=['tp_clock'],
        spatial_loss_weights={'tp_clock': 0.25},
        reference_arm='tp',
        reference_root=str(V25_OUT),
        user_scope='2026-12-11 user-approved single-variable ablation: add query_clock (+512 params) on top of winning v2.5 tp; 2 seeds 17/42; auto Rank-64 calibration & diagnostics if promoted; 2020 & 222 test stations locked',
        terminal_2020_read=False,
        test_sources_opened=0,
        source_hashes={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__),
                Path(engine.__file__),
                ROOT / 'research/ground_field_v2/v25_probability.py',
                ROOT / 'research/ground_field_v2/v24_evaluate.py',
                ROOT / 'src/gnss_field/ground_field/v25.py',
                ROOT / 'src/gnss_field/ground_field/v24.py',
                ROOT / 'src/gnss_field/ground_field/v22.py',
            ]
        },
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('anchors.npy', 'samples_17.npz', 'samples_42.npz'):
        dest = OUT / name
        if dest.exists():
            if sha(dest) != sha(V25_OUT / name):
                raise ValueError(f'Frozen v2.5 schedule/anchor mismatch: {name}')
        else:
            shutil.copy2(V25_OUT / name, dest)
    cfg['reuse_hashes'] = {name: sha(OUT / name) for name in ('anchors.npy', 'samples_17.npz', 'samples_42.npz')}
    validate_existing_contract(OUT / 'protocol.json', cfg)
    engine.write(OUT / 'protocol.json', cfg)
    engine.write(EVIDENCE / 'activation.json', cfg)
    ds = MeteoDataset(ROOT / 'artifacts/ground_field_v2/data_v1', device, stats['mean'], stats['std'])
    ds.mean = np.asarray(cfg['normalization']['mean'], dtype='f4')
    ds.std = np.asarray(cfg['normalization']['std'], dtype='f4')
    engine.OUT = OUT
    engine.EVIDENCE = EVIDENCE
    return ds, cfg


def preflight(ds, cfg, samples):
    i = int(np.flatnonzero(samples['context'].sum(1) > 300)[0])
    obs, req, y, mask = ds.batch(int(samples['issues'][i]), np.flatnonzero(samples['context'][i]), samples['query'][i])
    trial = copy.deepcopy(cfg)
    trial['arms']['tp'] = {'operator': 'hybrid', 'meteo': True}
    base_net = engine.build(ds, trial, 'tp', 17)
    base_params = sum(p.numel() for p in base_net.parameters())
    del base_net

    net = engine.build(ds, cfg, 'tp_clock', 17)
    clock_params = sum(p.numel() for p in net.parameters())
    param_delta = clock_params - base_params
    if param_delta != 512:
        raise ValueError(f'Expected +512 query_clock parameters, got {param_delta}')

    with torch.no_grad():
        mu0 = net(obs, req).mean
        req_12 = ForecastRequest(req.geometry, req.leads, req.keys, req.target_hours + 12)
        req_season = ForecastRequest(req.geometry, req.leads, req.keys, req.target_hours + 182 * 24)
        diff_12 = float((net(obs, req_12).mean - mu0).abs().max() * ds.std[0])
        diff_season = float((net(obs, req_season).mean - mu0).abs().max() * ds.std[0])
    max_clock_diff = max(diff_12, diff_season)
    if not np.isfinite(max_clock_diff) or max_clock_diff <= 1e-4:
        raise ValueError(f'Target-hour clock sensitivity check failed: {max_clock_diff}')

    opt = torch.optim.AdamW(net.parameters(), lr=cfg['learning_rate'], weight_decay=.01)
    for _ in range(2):
        opt.zero_grad()
        mean_objective(net(obs, req).mean, y, mask, req.geometry, .25).backward()
        opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for _ in range(5):
        opt.zero_grad()
        for _ in range(2):
            loss = mean_objective(net(obs, req).mean, y, mask, req.geometry, .25)
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    torch.cuda.synchronize()
    seconds = (time.monotonic() - start) / 5
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    finite = bool(torch.isfinite(loss))
    del net, opt
    torch.cuda.empty_cache()

    report = {
        'arm': 'tp_clock',
        'reference': 'tp',
        'parameters': clock_params,
        'reference_parameters': base_params,
        'parameter_delta': param_delta,
        'seconds_per_update': seconds,
        'peak_MB': peak_mb,
        'clock_sensitivity_12h_mm': diff_12,
        'clock_sensitivity_182d_mm': diff_season,
        'clock_sensitivity_max_diff': max_clock_diff,
        'finite_loss': finite,
        'passed': bool(finite and peak_mb < 4096 and param_delta == 512 and max_clock_diff > 1e-4),
        'scope': 'disposable warmup2 + 5 accumulation2 updates; exact +512 clock check; no weights reused',
    }
    engine.write(EVIDENCE / 'preflight.json', report)
    if not report['passed']:
        raise RuntimeError('Preflight compute/clock gate failed')


def select_vs_tp(ds, cfg):
    summary = {}
    groups = development_units(ds)
    for density in (.1, .2, .4):
        changes = []
        space = []
        scores = {}
        for seed in cfg['seeds']:
            with np.load(OUT / 'mean' / f'tp_clock_{seed}' / 'mean_evaluation.npz') as z:
                a = dict(z)
            with np.load(V25_OUT / 'mean' / f'tp_{seed}' / 'mean_evaluation.npz') as z:
                b = dict(z)
            for key in ('mask', 'origins', 'layouts'):
                np.testing.assert_array_equal(a[key], b[key])
            ix = np.array([str(k).endswith('_' + str(density)) for k in a['layouts']])
            weights = np.r_[np.ones((1, len(a['origins']))), calendar_block_weights(a['origins'], 2000, 7, 20261210)]
            means = [np.stack([macro(x['errors'][ix, ..., h], x['mask'][ix, ..., h], weights) for h in (0, 6)]) for x in (a, b)]
            spaces = [np.stack([spatial_scores(x['errors'][ix, ..., h], x['mask'][ix, ..., h], groups) for h in (0, 6)]) for x in (a, b)]
            changes.append(means[0] - means[1])
            space.append(spaces[0] - spaces[1])
            scores[str(seed)] = {'tp_clock': means[0][:, 0].tolist(), 'tp': means[1][:, 0].tolist()}
        delta = np.mean(changes, 0)
        combined = delta.mean(0)
        summary[str(density)] = {
            'scores_h0_F6_mm': scores,
            'delta_mm': float(combined[0]),
            'ci95_mm': np.quantile(combined[1:], [.025, .975]).tolist(),
            'primary_ci95_mm': np.quantile(combined[1:], [.025, .975]).tolist(),
            'h0_F6_delta_mm': delta[:, 0].tolist(),
            'seed_primary_delta_mm': [float(d[:, 0].mean()) for d in changes],
            'spatial_primary_ci95_mm': np.quantile(np.mean(space, axis=(0, 1)), [.025, .975]).tolist(),
        }
    p = summary['0.2']
    passed = decision(p['seed_primary_delta_mm'], p['primary_ci95_mm'], p['h0_F6_delta_mm'], [summary['0.1'], summary['0.4']])
    result = {
        'arm': 'tp_clock',
        'reference': 'tp',
        'passed': passed,
        'by_density': summary,
        'scope': '2019 development, all registered stations with valid labels; not independent test',
    }
    engine.write(EVIDENCE / 'selection_tp_clock.json', result)
    return result


def evaluate_rank64_seed(net, base, ds, cfg, seed, folder):
    from research.ground_field_v2.v25_probability import atomic_npz, negative_rates, prepare_distribution, record

    origins, layouts = population(cfg, True)
    q = np.arange(len(ds.geometry['dev']))
    a, b = np.triu_indices(len(q), 1)
    distance = np.linalg.norm(ds.geometry['dev'][a, :2] - ds.geometry['dev'][b, :2], axis=-1) * 1000
    keep = (distance > 0) & (distance <= 150)
    a, b = a[keep], b[keep]
    units = development_units(ds)
    group_ids = np.unique(units)
    fields = ['energy', 'pair', 'increment', 'marginal', 'coverage', 'width', 'negative', 'dry_negative', 'group_energy']
    modes = ('diagonal', 'rank64')
    collected = {mode: {key: [] for key in fields} for mode in modes}
    std, mean = float(ds.std[0]), float(ds.mean[0])

    with torch.no_grad():
        for li, key in enumerate(layouts):
            layout = {mode: {field: [] for field in fields} for mode in modes}
            for issue in origins:
                row = record(base, ds, int(issue), cfg['split']['layouts'][key], q, 'dev')
                prepare_distribution(net, [row])
                z, e = keyed_draws(64, 64, row['keys'], row['leads'], seed, row['condition'], ds.device)
                f, d = row['f'], row['d']
                mu, y, valid = row['mu'][0], row['y'][0], row['mask'][0]
                sig = (f.square().sum(-1) + d.square()).sqrt()
                outputs = {'diagonal': mu + sig * e, 'rank64': mu + z @ f.T + d * e}
                for mode, x in outputs.items():
                    h = x.reshape(64, len(q), 7)
                    truth = y.reshape(len(q), 7)
                    mask = valid.reshape(len(q), 7)
                    cr = ensemble_crps(x, y).reshape(len(q), 7) * std
                    pair = ensemble_crps(h[:, a, 6] - h[:, b, 6], truth[a, 6] - truth[b, 6]) * std
                    pair = torch.where(mask[a, 6] & mask[b, 6], pair, float('nan'))
                    inc = ensemble_crps(h[:, :, 1:] - h[:, :, :-1], truth[:, 1:] - truth[:, :-1]) * std
                    inc = torch.where(mask[:, 1:] & mask[:, :-1], inc, float('nan'))
                    lower, upper = torch.quantile(h, torch.tensor([.05, .95], device=ds.device), dim=0)
                    masked = lambda t: torch.where(mask, t, float('nan')).cpu().numpy()
                    neg, dry_neg = negative_rates(h * std + mean, truth * std + mean, mask)
                    ge = []
                    for group in group_ids:
                        g = torch.as_tensor(np.repeat(units == group, 7), device=ds.device) & valid
                        ge.append(float(energy_score(x, y, g) * std) if g.any() else float('nan'))
                    rowout = {
                        'energy': float(energy_score(x, y, valid) * std),
                        'pair': pair.cpu().numpy(),
                        'increment': inc.cpu().numpy(),
                        'marginal': masked(cr),
                        'coverage': masked(((truth >= lower) & (truth <= upper)).float()),
                        'width': masked((upper - lower) * std),
                        'negative': neg.cpu().numpy(),
                        'dry_negative': dry_neg.cpu().numpy(),
                        'group_energy': ge,
                    }
                    for field in fields:
                        layout[mode][field].append(rowout[field])
            for mode in modes:
                for field in fields:
                    collected[mode][field].append(layout[mode][field])
            print(json.dumps({'stage': 'rank64_evaluation', 'seed': seed, 'layout': key, 'completed': li + 1}), flush=True)

    payload = {mode + '_' + field: np.asarray(collected[mode][field]) for mode in modes for field in fields}
    payload.update(origins=origins, layouts=np.array(layouts), group_ids=group_ids, pair_a=a, pair_b=b)
    atomic_npz(folder / 'evaluation.npz', payload)
    report = {
        mode: {field: float(np.nanmean(payload[mode + '_' + field])) for field in ('energy', 'pair', 'increment', 'marginal', 'coverage', 'width', 'negative', 'dry_negative')}
        for mode in modes
    }
    report['scope'] = '2019 development; 64 iid members; fixed-mean diagonal vs Rank-64 correlation'
    engine.write(folder / 'evaluation.json', report)
    engine.write(EVIDENCE / 'probability' / f'seed{seed}.json', report)


def calibrate_rank64_and_diagnose(ds, cfg):
    from research.ground_field_v2 import v22_evaluate as old_ev, v24_evaluate as audit
    from research.ground_field_v2.v25_probability import calibration_cache, optimize_head, restore_mean

    data = []
    training_reports = {}
    for seed in cfg['seeds']:
        folder = OUT / 'probability' / f'seed{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        base = restore_mean(ds, cfg, 'tp_clock', OUT, seed)
        torch.manual_seed(seed + 500)
        net = CalibratedField(base, rank=64).to(ds.device)
        train_cache = calibration_cache(base, ds, cfg, seed, 'fit', 256)
        valid_cache = calibration_cache(base, ds, cfg, seed, 'selection', 64)
        scale_rep = optimize_head(net, train_cache, valid_cache, cfg, folder, 'scale')
        net.freeze_scale()
        net.use_correlation = True
        corr_rep = optimize_head(net, train_cache, valid_cache, cfg, folder, 'correlation')
        training_reports[str(seed)] = {'scale': scale_rep, 'correlation': corr_rep}
        engine.write(EVIDENCE / 'probability' / f'training_{seed}.json', training_reports[str(seed)])
        if not (folder / 'evaluation.npz').exists():
            evaluate_rank64_seed(net, base, ds, cfg, seed, folder)
        with np.load(folder / 'evaluation.npz') as z:
            data.append(dict(z))
        del net, base, train_cache, valid_cache
        torch.cuda.empty_cache()

    origins = data[0]['origins']
    ix = np.array([str(k).endswith('_0.2') for k in data[0]['layouts']])
    weights = np.r_[np.ones((1, len(origins))), calendar_block_weights(origins, 2000, 7, 20261210)]

    def time_scores(values):
        if values.ndim > 2:
            values = np.nanmean(values, axis=tuple(range(2, values.ndim)))
        valid = np.isfinite(values)
        return np.einsum('lo,ro->r', np.nan_to_num(values), weights) / np.maximum(np.einsum('lo,ro->r', valid.astype(float), weights), 1)

    contrasts = {}
    for metric in ('energy', 'pair', 'increment', 'marginal'):
        changes = [time_scores(d['rank64_' + metric][ix]) - time_scores(d['diagonal_' + metric][ix]) for d in data]
        avg = np.mean(changes, 0)
        contrasts[metric] = {
            'delta_mm': float(avg[0]),
            'seed_delta_mm': [float(x[0]) for x in changes],
            'time_ci95_mm': np.quantile(avg[1:], [.025, .975]).tolist(),
        }
    by_density = {}
    for density in (.1, .2, .4):
        keep = np.array([str(k).endswith('_' + str(density)) for k in data[0]['layouts']])
        by_density[str(density)] = {}
        for mode in ('diagonal', 'rank64'):
            row = {}
            for metric in ('energy', 'pair', 'increment', 'marginal', 'coverage', 'width', 'negative', 'dry_negative'):
                pieces = [d[mode + '_' + metric][keep] for d in data]
                count = sum(int(np.isfinite(x).sum()) for x in pieces)
                row[metric] = float(sum(np.nansum(x) for x in pieces) / count) if count else None
            by_density[str(density)][mode] = row

    prob_summary = {
        'selected_distribution': 'rank64',
        'rank64_vs_diagonal_at_0.2': contrasts,
        'by_density': by_density,
        'training': training_reports,
        'scope': '2019 development; frozen tp_clock mean; 90 fit / 30 selection internal calibration; Rank-64 vs same-mean diagonal',
    }
    engine.write(EVIDENCE / 'probability_summary.json', prob_summary)

    old_ev.OUT = OUT
    old_ev.EVIDENCE = EVIDENCE
    audit.OUT = OUT
    audit.EVIDENCE = EVIDENCE
    diag_cfg = copy.deepcopy(cfg)
    diag_cfg['arms']['hybrid'] = {'operator': 'hybrid'}
    audit.diagnostics(ds, diag_cfg, 'tp_clock')
    return prob_summary


def write_report(sel, prob_summary):
    lines = [
        '# Ground Field v2.5 tp_clock（T/P + query_clock）单变量消融结果',
        '',
        f"- 相对 `v2.5 tp` 是否通过晋级门槛：`{sel['passed']}`",
        '- 信息口径：与 `v2.5 tp` 相同（`CAS_AIR` 历史 `T/P` 辅助回放，仅条件站输入）；`2020` 年与 `222` 测试站保持锁定（0 读取）。',
        '- 评价范围：2019 开发集，180 起点 × 9 布局，双种子（17、42）配对比较。',
        '',
        '| 密度 | `tp` h0 / F6 (mm) | `tp_clock` h0 / F6 (mm) | 综合 Δ (95% 时间块 CI) | h0 Δ | F6 Δ |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for density in ('0.1', '0.2', '0.4'):
        row = sel['by_density'][density]
        tp_vals = np.mean([r['tp'] for r in row['scores_h0_F6_mm'].values()], 0)
        clk_vals = np.mean([r['tp_clock'] for r in row['scores_h0_F6_mm'].values()], 0)
        dh0, df6 = row['h0_F6_delta_mm']
        ci = row['ci95_mm']
        lines.append(
            f"| {float(density):.0%} | {tp_vals[0]:.4f} / {tp_vals[1]:.4f} | {clk_vals[0]:.4f} / {clk_vals[1]:.4f} | "
            f"{row['delta_mm']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {dh0:+.4f} | {df6:+.4f} |"
        )
    if prob_summary is not None:
        r20 = prob_summary['by_density']['0.2']['rank64']
        c20 = prob_summary['rank64_vs_diagonal_at_0.2']
        lines += [
            '',
            '## Rank-64 联合概率校准（20% 密度，基于冻结 `tp_clock` 均值）',
            '',
            f"- 站对差 CRPS (50–150 km F6)：`{r20['pair']:.4f} mm`（相对同均值对角 `{c20['pair']['delta_mm']:+.4f} mm`）",
            f"- 小时增量 CRPS：`{r20['increment']:.4f} mm`（相对同均值对角 `{c20['increment']['delta_mm']:+.4f} mm`）",
            f"- Energy Score：`{r20['energy']:.4f} mm`；边际 CRPS：`{r20['marginal']:.4f} mm`；90% 覆盖率：`{r20['coverage']*100:.2f}%`",
        ]
    else:
        lines += ['', '未触发 Rank-64 校准与详细诊断（因均值未通过相对 `v2.5 tp` 的晋级门槛）。']
    lines += ['', '[配对选择明细](selection_tp_clock.json) · [预检回执](preflight.json)']
    (EVIDENCE / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf8')


def run_campaign(preflight_only=False):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not preflight_only and (EVIDENCE / 'completion.json').exists():
        print('tp_clock campaign already complete; skipping.', flush=True)
        return
    ds, cfg = prepare()
    samples = {}
    for seed in cfg['seeds']:
        with np.load(OUT / f'samples_{seed}.npz') as z:
            samples[seed] = dict(z)
    if not (EVIDENCE / 'preflight.json').exists():
        preflight(ds, cfg, samples[17])
    elif not json.loads((EVIDENCE / 'preflight.json').read_text(encoding='utf8'))['passed']:
        raise RuntimeError('Preflight failed')
    if preflight_only:
        return

    status = {'status': 'RUNNING', 'pid': os.getpid(), 'started_unix': time.time(), 'completed': [], 'stage': 'mean', 'arm': 'tp_clock'}
    try:
        for seed in cfg['seeds']:
            status.update(stage='mean', seed=seed)
            engine.write(OUT / 'campaign_status.json', status)
            engine.train(ds, cfg, 'tp_clock', seed, samples[seed])
            status['completed'].append(f'tp_clock_{seed}')
        status.update(stage='selection')
        engine.write(OUT / 'campaign_status.json', status)
        sel = select_vs_tp(ds, cfg)
        prob_summary = None
        if sel['passed']:
            status.update(stage='probability_and_diagnostics')
            engine.write(OUT / 'campaign_status.json', status)
            prob_summary = calibrate_rank64_and_diagnose(ds, cfg)
        write_report(sel, prob_summary)
        hashes = {str(p.relative_to(ROOT)): sha(p) for p in OUT.rglob('*.pt')}
        engine.write(EVIDENCE / 'checkpoint_hashes.json', hashes)
        status.update(
            status='COMPLETE',
            stage='archived',
            passed_vs_tp=sel['passed'],
            winner='tp_clock' if sel['passed'] else 'tp',
            finished_unix=time.time(),
            terminal_2020_read=False,
            test_sources_opened=0,
        )
        engine.write(OUT / 'campaign_status.json', status)
        engine.write(EVIDENCE / 'completion.json', status)
    except BaseException as exc:
        status.update(status='STOPPED', error=repr(exc))
        engine.write(OUT / 'campaign_status.json', status)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight-only', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        run_campaign(preflight_only=True)
        return
    with (OUT / 'campaign.lock').open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('Another v2.5 tp_clock campaign owns this output directory')
        try:
            run_campaign(preflight_only=False)
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
