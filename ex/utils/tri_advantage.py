"""meta-table: per-cell advantage of triangular variants in BDRE-gap units.

per step2 cell c and family with base method b:
  adv_c(b) = ( err_c(b) - min over b's triangular variants err_c )
             / | err_c(BDRE) - err_c(b) |
numerator: advantage of choosing the (best) triangular variant over its base;
denominator: advantage of choosing the base over BDRE. the denominator is taken
in absolute value so the sign always reads tri-vs-base (on cells where BDRE
beats the base a signed denominator would flip it). FMDRE_S2 is ignored.
a (benchmark, family) entry pools all cells: tukey-IQR-filtered (1.5 fences)
median [q1, q3] of adv. (a median-of-stratum-medians cross-check agrees
in sign on every non-trivial entry.)

a second table reports each baseline's median relative regret per benchmark:
per cell, regret(m) = (err(m) - best baseline) / (worst - best baseline) over
the 7 baselines only (ties -> 0), aggregated with the same filtered-median
pipeline.

the model_selection row uses variant tr8192_te4096 (fairest showcase across
families of the four variants); mnist_uncond is omitted (no step2 data).

reads the same archived per-cell results the step4s plot; writes
notes/tri_advantage_meta.md (table only, definition lives here). run
from repo root with the dpe env roots exported and PYTHONPATH=.
"""
from __future__ import annotations

import os

import h5py
import numpy as np
import yaml


def fmt2(med, q1, q3) -> str:
    """'med [q1, q3]' at 2 decimals, negative zero normalized."""
    def r(v):
        s = f'{v:.2f}'
        return '0.00' if s == '-0.00' else s
    return f'{r(med)} [{r(q1)}, {r(q3)}]'


FAMILIES = [
    ('MDRE',          ['TriangularMDRE']),
    ('MultiHeadTDRE', ['MultiHeadTriangularTDRE']),
    ('TSM',           ['TriangularTSM']),
    ('CTSM',          ['TriangularCTSM_V1', 'TriangularCTSM_V2', 'TriangularCTSM_V3']),
    ('VFM',           ['TriangularVFM_V1', 'TriangularVFM_V2', 'TriangularVFM_V3']),
    ('FMDRE',         ['TriangularFMDRE']),
]
BASE_ALIAS = {'MDRE': ['MDRE', 'MDRE_15']}   # per-benchmark base naming

OUT_PATH = 'notes/tri_advantage_meta.md'


def resolve_base(name, present):
    """the benchmark's spelling of a base method (MDRE vs MDRE_15), or None."""
    for cand in BASE_ALIAS.get(name, [name]):
        if cand in present:
            return cand
    return None


BASELINES = ['BDRE', 'MDRE', 'MultiHeadTDRE', 'TSM', 'CTSM', 'VFM', 'FMDRE']


def filtered_med(vals):
    """tukey-filtered (1.5 fences) med [q1, q3] cell string; '--' if empty."""
    if vals.size == 0:
        return '--'
    q1, q3 = np.percentile(vals, [25, 75])
    fence = 1.5 * (q3 - q1)
    kept = vals[(vals >= q1 - fence) & (vals <= q3 + fence)]
    k1, med, k3 = np.percentile(kept, [25, 50, 75])
    return fmt2(med, k1, k3)


def baseline_regret_cells(err):
    """per-cell relative regret across the 7 baselines -> row of table cells.

    regret(m) = (err(m) - best baseline) / (worst - best baseline); 0 = best
    baseline on the cell, 1 = worst; exact ties -> 0. cells need >= 2 finite
    baselines. aggregated per baseline as the tukey-filtered median [q1, q3].
    """
    names = {n: resolve_base(n, err) for n in BASELINES}
    present = [m for m in names.values() if m]
    E = np.stack([err[m] for m in present]).astype(np.float64)   # (K, C)
    finite = np.isfinite(E)
    enough = finite.sum(axis=0) >= 2
    best = np.where(finite, E, np.inf).min(axis=0)
    worst = np.where(finite, E, -np.inf).max(axis=0)
    span = worst - best
    reg = (E - best[None]) / np.where(enough & (span > 0), span, np.nan)[None]
    tied = enough & (span == 0)
    reg = np.where(np.broadcast_to(tied[None], reg.shape) & finite, 0.0, reg)

    cells = []
    for n in BASELINES:
        if names[n] is None:
            cells.append('N/A')
            continue
        r = reg[present.index(names[n])]
        cells.append(filtered_med(r[np.isfinite(r)]))
    return cells


def family_cells(err):
    """err: dict method -> (n_cells,) abs eldr error. returns row of table cells.

    procedure per family: best triangular variant per cell -> (base - tri) /
    |BDRE - base| ratios -> tukey-filtered median [q1, q3].
    """
    bdre = err.get('BDRE')
    cells = []
    for name, tris in FAMILIES:
        b = resolve_base(name, err)
        tris = [t for t in tris if t in err]
        if b is None or not tris or bdre is None:
            cells.append('N/A')
            continue
        T = np.stack([err[t] for t in tris]).astype(np.float64)  # (V, C)
        best_tri = np.where(np.isfinite(T), T, np.inf).min(axis=0)
        best_tri = np.where(np.isfinite(best_tri), best_tri, np.nan)
        e0 = err[b].astype(np.float64)
        ok = np.isfinite(e0) & np.isfinite(best_tri)
        with np.errstate(divide='ignore', invalid='ignore'):
            adv = (e0[ok] - best_tri[ok]) / np.abs(bdre.astype(np.float64)[ok] - e0[ok])
        cells.append(filtered_med(adv[np.isfinite(adv)]))
    return cells


def from_summary(path, key):
    """semisynth-style flat per-cell summary: {key}_{m} datasets, methods attr."""
    with h5py.File(path, 'r') as f:
        methods = [m.decode() if isinstance(m, bytes) else m for m in f.attrs['methods']]
        return {m: f[f'{key}_{m}'][:].astype(np.float64)
                for m in methods if f'{key}_{m}' in f}


def load_eig():
    with h5py.File('ex/synth/eig/raw_results/results_d=3,nsamples=10000.h5', 'r') as f:
        true = f['true_eigs_arr'][:].astype(np.float64)
        return {k[len('est_eigs_arr_'):]: np.abs(f[k][:].squeeze() - true)
                for k in f.keys() if k.startswith('est_eigs_arr_')}


def load_elbo():
    with h5py.File('ex/synth/elbo/processed_results/summary.h5', 'r') as f:
        true = f['true_eldrs'][:].astype(np.float64)
    with h5py.File('ex/synth/elbo/raw_results/results_d=3,n_p0p1=20000,n_pstar=10000.h5', 'r') as f:
        return {k[len('est_eldrs_arr_'):]: np.abs(f[k][:].squeeze() - true)
                for k in f.keys() if k.startswith('est_eldrs_arr_')}


def load_model_selection(tag='tr8192_te4096'):
    """cell = (row, test_set); err vs the analytic population eldr (as step3)."""
    from ex.synth.model_selection.variants import resolve
    _, config = resolve(tag)
    with h5py.File(f"{config['data_dir']}/dataset_newpstar.h5", 'r') as f:
        if 'true_eldr_analytic_arr' in f:
            true = f['true_eldr_analytic_arr'][:].astype(np.float64)
        else:
            from ex.synth.model_selection.dists import true_eldr_arr
            true = true_eldr_arr(f['mu0_arr'][:], f['Sigma0_arr'][:],
                                 f['mu1_arr'][:], f['Sigma1_arr'][:]).astype(np.float64)
    with h5py.File(f"{config['raw_results_dir']}/new_pstar.h5", 'r') as f:
        return {k[len('est_ldrs_arr_'):]: np.abs(f[k][:].mean(axis=2) - true).ravel()
                for k in f.keys() if k.startswith('est_ldrs_arr_')}


def load_occupancy(config_path='scratch/plot_gold_configs/occupancy_config_gold.yaml'):
    """recompute per-cell eldr err from the gather + ground-truth files (aligned)."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    enc = config['encoding']
    subdir = os.path.join(enc['type'], f"sigma_{enc['sigma']:.3f}")
    data_dir = os.path.join(os.path.expandvars(config['data_dir']), subdir)
    gather = os.path.join(config['raw_results_dir'], subdir, 'results_all_cells.h5')
    n_k1 = len(config['kl_targets']['k1_values'])
    n_beta = len(config['kl_targets']['beta_values'])

    with h5py.File(gather, 'r') as gf:
        keys = [k for k in gf.keys() if k.startswith('est_ldrs_')]
        n_cells = gf[keys[0]].shape[0]
        n_seeds = n_cells // (n_k1 * n_beta)
        err = {k[len('est_ldrs_'):]: np.full(n_cells, np.nan) for k in keys}
        for idx in range(n_cells):
            seed = idx % n_seeds
            beta = (idx // n_seeds) % n_beta
            k1 = idx // (n_seeds * n_beta)
            path = os.path.join(data_dir, f'kl1_{k1}_beta_{beta}_seed_{seed}.h5')
            if not os.path.exists(path):
                continue
            with h5py.File(path, 'r') as df:
                if 'integrated_eldr' in df.attrs:
                    true = float(df.attrs['integrated_eldr'])
                else:
                    true = float(df['true_ldrs_smoothed'][:].mean())
            for k in keys:
                est = gf[k][idx]
                if not np.any(np.isnan(est)):
                    err[k[len('est_ldrs_'):]][idx] = abs(float(est.mean()) - true)
    return err


BENCHMARKS = [
    ('eig',             load_eig),
    ('elbo',            load_elbo),
    ('model_selection', load_model_selection),
    ('occupancy',       load_occupancy),
    ('mnist',           lambda: from_summary('ex/semisynth/mnist/processed_results/summary.h5', 'eldr_abs_err')),
    ('dbpedia',         lambda: from_summary('ex/semisynth/dbpedia/processed_results/summary.h5', 'eldr_abs_err')),
    ('pendulum',        lambda: from_summary('ex/semisynth/pendulum/processed_results/summary.h5', 'eldr_abs_err')),
]

COL_LABELS = {'MultiHeadTDRE': 'MHTDRE'}


def md_table(header, rows):
    return ['| ' + ' | '.join(header) + ' |',
            '|' + '|'.join(['---'] * len(header)) + '|'] + \
           ['| ' + ' | '.join(r) + ' |' for r in rows]


def main():
    adv_rows, reg_rows = [], []
    for name, loader in BENCHMARKS:
        err = loader()
        adv_rows.append([name] + family_cells(err))
        reg_rows.append([name] + baseline_regret_cells(err))
        print(f'{name}: {len(next(iter(err.values())))} cells, {len(err)} methods')

    adv_header = ['Benchmark'] + [COL_LABELS.get(n, n) for n, _ in FAMILIES]
    reg_header = ['Benchmark'] + [COL_LABELS.get(n, n) for n in BASELINES]
    lines = (['# Triangular advantage meta-table', '']
             + md_table(adv_header, adv_rows)
             + ['', '## Baseline median relative regret (across baselines)', '']
             + md_table(reg_header, reg_rows))
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'wrote {OUT_PATH}')


if __name__ == '__main__':
    main()
