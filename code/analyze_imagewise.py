#!/usr/bin/env python3
"""Read-only post-hoc image-wise spatial evaluation of saved forward predictions.

Run real-data analysis on the experiment server. No fitting, feature extraction, or voxel selection.
See IMAGEWISE_ANALYSIS.md for definitions and interpretation.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')


def spatial_matrix(pred, truth):
    """C[i,j] = Pearson(prediction for image i, real response for image j)."""
    pred, truth = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if pred.ndim != 2 or pred.shape != truth.shape or pred.shape[1] < 2:
        raise ValueError('Expected equal image x voxel matrices with >=2 voxels')
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError('Nonfinite source values; refusing silent voxel removal')
    def normalize(a):
        z = a - a.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(z, axis=1)
        valid = norm > 1e-12
        return np.divide(z, norm[:, None], out=np.zeros_like(z),
                         where=valid[:, None]), valid
    p, vp = normalize(pred)
    y, vy = normalize(truth)
    c = np.clip(p @ y.T, -1, 1)
    c[~vp, :] = np.nan
    c[:, ~vy] = np.nan
    return c


def row_mean(c, mask):
    valid = mask & np.isfinite(c)
    count = valid.sum(axis=1)
    value = np.divide(np.where(valid, c, 0).sum(axis=1), count,
                      out=np.full(len(c), np.nan), where=count > 0)
    return value, count


def image_statistics(c, concepts):
    """Every wrong-image comparison is predicted-real, never predicted-predicted."""
    n = len(c)
    wrong = ~np.eye(n, dtype=bool)
    samecat = np.asarray(concepts)[:, None] == np.asarray(concepts)[None, :]
    out = {'matched_r': np.diag(c).copy()}
    for label, mask in [('all', wrong), ('same_category', wrong & samecat),
                        ('different_category', wrong & ~samecat)]:
        out[f'wrong_{label}_r'], out[f'wrong_{label}_n'] = row_mean(c, mask)
        out[f'margin_{label}'] = out['matched_r'] - out[f'wrong_{label}_r']
    # Diagnostic forced-choice win fraction; ties receive half credit.
    valid = wrong & np.isfinite(c) & np.isfinite(out['matched_r'])[:, None]
    tied = np.isclose(c, out['matched_r'][:, None], rtol=0, atol=1e-12)
    wins = ((out['matched_r'][:, None] > c) & ~tied).astype(float) + .5 * tied
    den = valid.sum(axis=1)
    out['pairwise_win_fraction'] = np.divide((wins * valid).sum(axis=1), den,
                                             out=np.full(n, np.nan), where=den > 0)
    return pd.DataFrame(out)


METRICS = ['matched_r', 'wrong_all_r', 'wrong_same_category_r',
           'wrong_different_category_r', 'margin_all', 'margin_same_category',
           'margin_different_category', 'pairwise_win_fraction']


def bootstrap_mean(values, concepts, repetitions, seed):
    """Resample categories; all images in selected categories move together.

    Values and distractor references remain fixed; this is a conditional CI,
    not a resampling of training sets or of the distractor population.
    """
    values = np.asarray(values, dtype=float)
    groups = [values[np.asarray(concepts) == c] for c in np.unique(concepts)]
    sums = np.array([np.nansum(g) for g in groups])
    counts = np.array([np.isfinite(g).sum() for g in groups])
    if counts.sum() == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(repetitions, len(groups)))
    denom = counts[draws].sum(axis=1)
    boot = np.divide(sums[draws].sum(axis=1), denom,
                     out=np.full(repetitions, np.nan), where=denom > 0)
    return np.nanquantile(boot, [.025, .975])


def check_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    return actual


def discover(source, prepared, representations):
    contract = read_json(source / 'contract.json')
    if read_json(source / 'COMPLETE.json').get('status') != 'complete':
        raise ValueError('Source formal run is not marked complete')
    cfg = contract['config']
    if not set(representations).issubset(cfg['representations']):
        raise ValueError('Requested representation is missing from source contract')
    manifest_path = prepared / 'manifest.csv'
    check_hash(manifest_path, contract['inputs']['manifest'])
    manifest = pd.read_csv(manifest_path)
    if manifest.stimulus.duplicated().any() or manifest.concept.isna().any():
        raise ValueError('Invalid manifest labels')
    cells, observed = [], set()
    for p in sorted((source / 'cells').glob('*/metrics.json')):
        m = read_json(p)
        if m['direction'] != 'forward' or m['representation'] not in representations:
            continue
        m['subject'] = str(m['subject']).zfill(2)
        key = (m['seed'], m['model'], m['representation'], m['subject'])
        if key in observed:
            raise ValueError(f'Duplicate cell {key}')
        observed.add(key)
        cells.append((p, m))
    expected = set(itertools.product(cfg['seeds'], cfg['models'], representations,
                                    [str(s).zfill(2) for s in cfg['subjects']]))
    if observed != expected:
        raise ValueError(f'Cell inventory mismatch: missing={expected-observed}, extra={observed-expected}')
    return contract, manifest, cells


def plot_results(summary, out, synthetic=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors, markers = ['#0072B2', '#D55E00', '#009E73'], ['o', 's', '^']
    rows = [('matched_r', 'Matched spatial Pearson r'),
            ('margin_all', 'Matched minus\nall wrong images'),
            ('margin_same_category', 'Matched minus\nsame-category wrong image')]
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'}):
        for rep, data in summary.groupby('representation'):
            subjects = sorted(data.subject.unique())
            fig, axes = plt.subplots(3, len(subjects), figsize=(4.3*len(subjects), 9),
                                     squeeze=False, layout='constrained', sharey='row')
            for row, (metric, title) in enumerate(rows):
                for col, sub in enumerate(subjects):
                    ax = axes[row, col]
                    part = data[(data.subject == sub) & (data.metric == metric)]
                    for j, (model, group) in enumerate(part.groupby('model')):
                        pivot = group.pivot(index='seed', columns='condition', values='mean')
                        offset = (j - .5) * .045
                        for _, r in pivot.iterrows():
                            ax.plot(np.array([0, 1])+offset, r[['id', 'ood']],
                                    color=colors[j % 3], alpha=.20, lw=.8)
                        ax.plot(np.array([0, 1])+offset, pivot[['id', 'ood']].mean(),
                                color=colors[j % 3], marker=markers[j % 3], lw=2,
                                label=model)
                    ax.axhline(0, color='.45', lw=.8, linestyle='--')
                    ax.set_xticks([0, 1], ['ID', 'OOD'])
                    ax.set_xlim(-.18, 1.18)
                    ax.set_title(f'Subject {sub}')
                    if col == 0:
                        ax.set_ylabel(title)
                    if row == 0:
                        ax.legend(frameon=False, fontsize=9)
            prefix = 'SYNTHETIC SOFTWARE TEST | ' if synthetic else ''
            fig.suptitle(f'{prefix}{rep}: image-wise LOC spatial correlation\n'
                         'Thin lines: individual splits; thick: split mean. No population CI.',
                         fontsize=12)
            fig.savefig(out / f'overview_{rep}.png', dpi=300, facecolor='white')
            fig.savefig(out / f'overview_{rep}.pdf', facecolor='white')
            plt.close(fig)


def analyze(args):
    source, prepared, out = args.source.resolve(), args.prepared.resolve(), args.out.resolve()
    if source == out or source in out.parents or prepared == out or prepared in out.parents:
        raise ValueError('Output must be separate from source results and prepared inputs')
    if out.exists():
        raise FileExistsError(f'Output exists; choose a NEW directory: {out}')
    contract, manifest, cells = discover(source, prepared, args.representations)
    out.mkdir(parents=True)
    (out / 'cells').mkdir()
    summary, paired, audit = [], [], []
    with threadpool_limits(limits=args.threads):
        for index, (mpath, m) in enumerate(cells):
            base = {k: m[k] for k in ['seed', 'model', 'representation', 'subject']}
            splitpath = source / 'splits' / f'{m["seed"]}.json'
            split = read_json(splitpath)
            ppath = mpath.parent / 'predictions.npz'
            digest = check_hash(ppath, m['predictions_sha256'])
            with np.load(ppath, allow_pickle=False) as z:
                truth, ids = z['truth'].copy(), z['test_indices'].copy()
                preds = {c: z[c].copy() for c in ['id', 'ood']}
            if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                    or not np.array_equal(ids, split['test']) or len(set(ids)) != len(ids)
                    or np.any(ids < 0) or np.any(ids >= len(manifest))):
                raise ValueError(f'Test index/order mismatch: {ppath}')
            if truth.shape != (m['test_n'], m['brain_width']):
                raise ValueError(f'Truth shape mismatch: {ppath}')
            meta = manifest.iloc[ids][['stimulus', 'concept']].reset_index(drop=True)
            concepts = meta.concept.to_numpy()
            cell_dir = out / 'cells' / mpath.parent.name
            cell_dir.mkdir()
            tables = {}
            for condition in ['id', 'ood']:
                c = spatial_matrix(preds[condition], truth)
                t = image_statistics(c, concepts)
                t.insert(0, 'test_index', ids)
                t = pd.concat([meta, t], axis=1)
                for k, v in {**base, 'condition': condition}.items():
                    t[k] = v
                t.to_csv(cell_dir / f'{condition}_per_image.csv', index=False)
                if args.save_matrices:
                    np.savez_compressed(cell_dir / f'{condition}_matrix.npz',
                                        correlation=c, test_indices=ids)
                tables[condition] = t
                for metric in METRICS:
                    a = t[metric].to_numpy()
                    valid = a[np.isfinite(a)]
                    summary.append({**base, 'condition': condition, 'metric': metric,
                                    'mean': valid.mean() if len(valid) else np.nan,
                                    'median': np.median(valid) if len(valid) else np.nan,
                                    'q05': np.quantile(valid, .05) if len(valid) else np.nan,
                                    'q95': np.quantile(valid, .95) if len(valid) else np.nan,
                                    'n_valid': len(valid), 'n_total': len(a)})
            # Bootstrap paired differences on exactly the same images/categories.
            for metric in METRICS:
                a = tables['ood'][metric].to_numpy() - tables['id'][metric].to_numpy()
                valid = a[np.isfinite(a)]
                lo, hi = bootstrap_mean(a, concepts, args.bootstrap, args.seed + int(m['seed']))
                paired.append({**base, 'metric': metric,
                               'delta_mean_ood_minus_id': valid.mean() if len(valid) else np.nan,
                               'ci95_low': lo, 'ci95_high': hi, 'n_paired_images': len(valid),
                               'n_categories': len(np.unique(concepts))})
            audit.append({**base, 'predictions': str(ppath), 'sha256': digest,
                          'metrics_sha256': sha256(mpath), 'split_sha256': sha256(splitpath)})
            print(f'[{index+1}/{len(cells)}] {mpath.parent.name}', flush=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'cell_summary.csv', index=False)
    pd.DataFrame(paired).to_csv(out / 'paired_deltas.csv', index=False)
    summary.groupby(['subject', 'model', 'representation', 'condition', 'metric'])['mean'].agg(
        ['mean', 'min', 'max', 'count']).reset_index().rename(columns={
            'mean': 'mean_over_splits', 'min': 'min_split', 'max': 'max_split',
            'count': 'n_valid_splits'}).to_csv(out / 'per_subject_summary.csv', index=False)
    plot_results(summary, out, args.synthetic_label)
    write_json(out / 'analysis_contract.json', {
        'analysis': 'post-hoc forward image-wise spatial correlation; no retraining',
        'source': str(source), 'prepared': str(prepared), 'source_contract': contract,
        'script_sha256': sha256(Path(__file__)), 'source_contract_sha256': sha256(source/'contract.json'),
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'inputs': audit, 'python': sys.version, 'host': platform.node(),
        'packages': {'numpy': np.__version__, 'pandas': pd.__version__},
        'spatial_axis': 'All saved LOC voxels, same order; no selection or voxelwise rescaling',
        'across_image_control': 'Prediction i versus real j; j != i. All / same / different category.',
        'undefined_correlations': 'Constant spatial patterns => NaN; finite counts reported, never replaced by zero',
        'bootstrap': 'Paired category bootstrap, conditional on fitted models and fixed distractor pool; no population inference',
        'summary': 'Arithmetic image mean is primary; median and 5/95 percentiles descriptive. Equal split weights per subject.',
        'limitations': ['Exploratory endpoint chosen after inspecting first-round results',
                        'Not a reproduction of Delavari et al.; dataset, fitting and controls differ',
                        'No independent audit of original trial-to-stimulus alignment',
                        'No voxel noise correction, no population p-values or independent-split claims'],
        'figure_description': 'Three rows: matched r, margin versus all wrong images, margin versus same-category wrong images. Columns: participants. ID/OOD paired lines; colors and markers identify CNNs.',
        'references': ['https://doi.org/10.1016/j.visres.2025.108641',
                       'https://doi.org/10.48550/arXiv.2609.00065']})
    outputs = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
    write_json(out / 'COMPLETE.json', {'status': 'complete', 'forward_cells': len(cells),
                                      'condition_scores': 2*len(cells), 'output_sha256': outputs})
    print(f'COMPLETE: {out}', flush=True)


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=root/'results/formal')
    p.add_argument('--prepared', type=Path, default=root/'work/prepared')
    p.add_argument('--out', type=Path, required=True, help='New output directory; existing paths refused')
    p.add_argument('--representations', nargs='+', choices=['raw', 'pca256'], default=['raw', 'pca256'])
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=20261128)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--save-matrices', action='store_true')
    p.add_argument('--synthetic-label', action='store_true', help='Watermark software-test figures only')
    args = p.parse_args()
    if args.bootstrap < 100 or args.threads < 1 or args.seed < 0:
        p.error('Require bootstrap >=100, threads >=1, seed >=0')
    if len(set(args.representations)) != len(args.representations):
        p.error('Duplicate representations')
    analyze(args)


if __name__ == '__main__':
    main()
