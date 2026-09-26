"""
Shared machinery for the (s, r) sensitivity study requested by the referee.

For each candidate pool size s in S_VALUES, every method is retrained from
scratch (with r_max = 10 selected modes), and the relative reconstruction
error is evaluated for every reduced dimension r = 1, ..., r_max exactly as
in the original experiment scripts (experiments/pulse.py, kse.py,
amr3Dchannel_u.py, amr3Dchannel_w.py):

  * greedy-QM / greedy-CM are re-run for every (s, r) pair;
  * for SparseModesNet, the trained decoder is reused and only the lifting
    matrix W is refit by least squares (model.update_nonlinear_weight) for
    each subset of modes (the first r selected modes, zero-padding the
    remaining r_max - r latent inputs), matching the original eval loops.

Everything is checkpointed under <results_dir>/s{S:03d}/ so an interrupted
run can be resumed: existing model .pth files are loaded instead of
retrained, and existing errors.npz files skip the whole evaluation loop
(pass --force to recompute).

Outputs (per experiment):
  * <results_dir>/s{S:03d}/model_<key>.pth, I_nn_<key>.npy, omegas_<key>.npy
  * <results_dir>/s{S:03d}/errors.npz
  * <results_dir>/reconstruction_errors.csv     (long format: s, r, method)
  * <results_dir>/selected_modes.csv            (SparseModesNet, all s and r)
  * <results_dir>/selected_modes_table.tex      (LaTeX table, booktabs)
  * <figure_path>                               (2x2 journal-quality figure)
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

from QM.quadmani import quadmani_greedy, _make_cubic_mapping_jax_fixed
import sparsemodesnet as smn
from sparsemodesnet.preprocess import preprocess


# %% #===================== Polynomial feature mappings ======================#
def quadratic_mapping_numpy(x):
    """Numpy version - must match the torch version exactly!"""
    if x.ndim == 1:
        n = x.shape[0]
        i_indices, j_indices = np.tril_indices(n)
        return x[i_indices] * x[j_indices]
    else:
        _, n = x.shape
        i_indices, j_indices = np.tril_indices(n)
        return x[:, i_indices] * x[:, j_indices]


def _cubic_mapping_numpy(x):
    """Vectorized computation of unique cubic terms x (x) x (x) x (NumPy)."""
    if x.ndim == 1:
        n = x.shape[0]
        i_range = np.arange(n)
        i_grid, j_grid, k_grid = np.meshgrid(
            i_range, i_range, i_range, indexing='ij')
        mask = (i_grid <= j_grid) & (j_grid <= k_grid)
        return x[i_grid[mask]] * x[j_grid[mask]] * x[k_grid[mask]]
    else:
        _, n = x.shape
        i_range = np.arange(n)
        i_grid, j_grid, k_grid = np.meshgrid(
            i_range, i_range, i_range, indexing='ij')
        mask = (i_grid <= j_grid) & (j_grid <= k_grid)
        return x[:, i_grid[mask]] * x[:, j_grid[mask]] * x[:, k_grid[mask]]


# %% #========================= Method evaluations ===========================#
def eval_greedy(X, r_test, s, reg, cubic=False):
    """Run greedy-QM (or greedy-CM) with pool size s and r_test modes.

    Returns (relative Frobenius reconstruction error, selected indices),
    mirroring the reconstruction-error loops of the original scripts.
    """
    if cubic:
        V, W, mu, I = quadmani_greedy(
            X, r_test, s, reg, np.array([], dtype=int),
            feature_map=_make_cubic_mapping_jax_fixed(max_r=r_test))
        mapping = _cubic_mapping_numpy
    else:
        V, W, mu, I = quadmani_greedy(
            X, r_test, s, reg, np.array([], dtype=int))
        mapping = quadratic_mapping_numpy
    V = np.asarray(V)
    W = np.asarray(W)
    mu = np.asarray(mu).reshape(-1, 1)
    Z = V.T @ (X - mu)
    Z_feat = mapping(Z.T).T
    X_recon = V @ Z + W @ Z_feat + mu
    rel_err = (np.linalg.norm(X - X_recon, ord='fro')
               / np.linalg.norm(X, ord='fro'))
    return float(rel_err), np.asarray(I)


def eval_smn_subset(model, config, X, X_proc, V_all, col_idx, r_max, device):
    """Evaluate a trained SparseModesNet decoder on a subset of modes.

    Uses the first len(col_idx) latent inputs (columns V_all[:, col_idx]),
    zero-padding the remaining r_max - r inputs, and REFITS the lifting
    matrix W by regularized least squares (model.update_nonlinear_weight)
    before computing the reconstruction -- exactly as in the original
    reconstruction-error loops.
    """
    d = X.shape[0]
    r_test = len(col_idx)
    V_tmp = np.zeros((d, r_max))
    V_tmp[:, :r_test] = V_all[:, col_idx]
    Z_input = torch.from_numpy((V_tmp.T @ X_proc).T).to(device)
    with torch.no_grad():
        model.eval()
        X_proc_tensor = torch.from_numpy(X_proc).to(device)
        # Retrain the weight matrix (lifting matrix W) for this subset
        _, X_lin, N_out = model(Z_input)
        resid = X_proc_tensor.T - X_lin
        model.update_nonlinear_weight(resid, N_out, config.training.reg_param)
        X_recon_tensor, _, _ = model(Z_input)
        X_recon = X_recon_tensor.cpu().numpy().T
        X_recon = config.preprocessing.backward(X_recon)
    rel_err = (np.linalg.norm(X - X_recon, ord='fro')
               / np.linalg.norm(X, ord='fro'))
    return float(rel_err)


def eval_pod(X, X_proc, V_all, r_test, config):
    """Leading-r POD reconstruction error (saved for reference, not plotted)."""
    V_lead = V_all[:, :r_test]
    X_recon = config.preprocessing.backward(V_lead @ (V_lead.T @ X_proc))
    return float(np.linalg.norm(X - X_recon, ord='fro')
                 / np.linalg.norm(X, ord='fro'))


# %% #====================== Training / checkpointing ========================#
def train_or_load_variant(X, variant, s, r_max, s_dir, device, force):
    """Train one SparseModesNet variant (or load its checkpoint).

    Returns (model, config, I_nn). The config always has the preprocessing
    forward/backward maps attached.
    """
    config = smn.SparseModesNetConfig.from_dict(
        variant['make_config'](s, r_max, device))
    model_path = s_dir / f"model_{variant['key']}.pth"
    I_path = s_dir / f"I_nn_{variant['key']}.npy"

    if model_path.exists() and not force:
        print(f"    [{variant['key']}] loading checkpoint {model_path}")
        model = torch.load(model_path, weights_only=False)
        # Attach preprocessing forward/backward maps to the config
        preprocess(X.astype(np.float64), config)
        I_nn = (np.load(I_path) if I_path.exists()
                else np.arange(r_max))
    else:
        print(f"    [{variant['key']}] training (s={s}, r={r_max}) ...")
        torch.manual_seed(42)  # same seed for every run, as in the paper
        t0 = time.time()
        model, I_nn, omegas, _, _ = smn.fit(X, config)
        print(f"    [{variant['key']}] done in {time.time() - t0:.1f} s")
        if variant['leading'] or I_nn is None:
            I_nn = np.arange(r_max)
        I_nn = np.asarray(I_nn)
        torch.save(model, model_path)
        np.save(I_path, I_nn)
        if omegas is not None:
            np.save(s_dir / f"omegas_{variant['key']}.npy", omegas)
    return model, config, np.asarray(I_nn)


def run_for_s(spec, X, s, device, force):
    """Train all methods for one pool size s and evaluate errors over r."""
    r_max = spec['r_max']
    s_dir = Path(spec['results_dir']) / f"s{s:03d}"
    s_dir.mkdir(parents=True, exist_ok=True)
    npz_path = s_dir / "errors.npz"

    # ---- Train (or load) every SparseModesNet variant ----
    trained = {}
    for variant in spec['smn_variants']:
        trained[variant['key']] = train_or_load_variant(
            X, variant, s, r_max, s_dir, device, force)

    if npz_path.exists() and not force:
        print(f"    errors.npz already exists for s={s}; skipping evaluation")
        return dict(np.load(npz_path))

    # ---- Shared quantities (identical preprocessing for all variants) ----
    ref_config = trained[spec['smn_variants'][0]['key']][1]
    X_proc = ref_config.preprocessing.forward(X)
    V_all = np.linalg.svd(X_proc, full_matrices=False)[0][:, :s]

    # ---- Sweep the reduced dimension r ----
    results = {'rs': np.arange(1, r_max + 1),
               'qm': [], 'cm': [], 'pod': []}
    for variant in spec['smn_variants']:
        results[variant['key']] = []

    for r_test in range(1, r_max + 1):
        print(f"    evaluating s={s}, r={r_test} ...")
        err_qm, _ = eval_greedy(X, r_test, s, spec['qm_reg'], cubic=False)
        err_cm, _ = eval_greedy(X, r_test, s, spec['cm_reg'], cubic=True)
        results['qm'].append(err_qm)
        results['cm'].append(err_cm)
        results['pod'].append(eval_pod(X, X_proc, V_all, r_test, ref_config))

        for variant in spec['smn_variants']:
            model, config, I_nn = trained[variant['key']]
            if variant['leading']:
                col_idx = np.arange(r_test)
            elif len(I_nn) >= r_test:
                col_idx = np.asarray(I_nn[:r_test])
            else:
                results[variant['key']].append(np.nan)
                continue
            try:
                err = eval_smn_subset(
                    model, config, X, X_proc, V_all, col_idx, r_max, device)
            except (torch.linalg.LinAlgError,
                    np.linalg.LinAlgError) as exc:
                print(f"    WARNING: {variant['key']} evaluation failed "
                      f"for s={s}, r={r_test}: {exc}\n"
                      f"             recording NaN and continuing")
                err = float('nan')
            results[variant['key']].append(err)

    results = {k: np.asarray(v) for k, v in results.items()}
    np.savez(npz_path, **results)
    print(f"    saved {npz_path}")
    return results


# %% #============================== Plotting ================================#
def plot_grid(spec, errors_by_s):
    """2x2 grid of reconstruction-error curves, one panel per pool size s."""
    s_values = spec['s_values']
    r_max = spec['r_max']
    fig, axes = plt.subplots(2, 2, figsize=(22, 13))
    any_nan = False

    for ax, s in zip(axes.flat, s_values):
        data = errors_by_s.get(s)
        if data is None:
            ax.set_title(rf'$s = {s}$ (missing)', fontsize=32)
            continue
        rs = np.asarray(data['rs'])
        for series in spec['plot_series']:
            vals = np.asarray(data[series['key']], dtype=float)
            # NaNs (failed evaluations) break the line, leaving a gap
            ax.semilogy(rs, vals, series['fmt'],
                        label=series['label'], color=series['color'],
                        markersize=15, linewidth=5,
                        **series.get('kwargs', {}))
            nan_mask = np.isnan(vals)
            if nan_mask.any():
                any_nan = True
                trans = mtransforms.blended_transform_factory(
                    ax.transData, ax.transAxes)
                ax.plot(rs[nan_mask], np.full(int(nan_mask.sum()), 0.03),
                        linestyle='none', marker='x', markersize=15,
                        mew=4, color=series['color'], transform=trans,
                        clip_on=False)
        ax.set_title(rf'$s = {s}$', fontsize=32)
        ax.tick_params(axis='both', which='major', labelsize=24)
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlim(left=0)
        ax.set_xticks(np.arange(0, r_max + 1, 2))

    for ax in axes[-1, :]:
        ax.set_xlabel(r'Number of Modes $r$', fontsize=28)
    fig.supylabel('Relative Reconstruction Error', fontsize=28)

    if spec.get('suptitle'):
        fig.suptitle(spec['suptitle'], fontsize=36)

    # Single legend for all methods, at the bottom outside the panels
    handles, labels = axes.flat[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc='lower center',
                     ncol=spec.get('legend_ncol', 3), fontsize=28,
                     frameon=False, handlelength=3,
                     bbox_to_anchor=(0.5, -0.02))
    for line in leg.get_lines():
        line.set_linewidth(6)

    if any_nan:
        fig.text(0.5, -0.06,
                 r'$\times$ on a panel bottom edge marks a failed '
                 'evaluation (NaN); the line is broken at that $r$.',
                 ha='center', fontsize=22)

    fig.tight_layout(
        rect=(0.03, 0.10, 1, 0.95 if spec.get('suptitle') else 1))
    figure_path = Path(spec['figure_path'])
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"saved figure {figure_path}")


# %% #====================== Selected-mode bookkeeping =======================#
def collect_selected_modes(spec):
    """Read the saved I_nn arrays of the (non-leading) SMN variants."""
    records = []
    for s in spec['s_values']:
        s_dir = Path(spec['results_dir']) / f"s{s:03d}"
        for variant in spec['smn_variants']:
            if variant['leading']:
                continue
            I_path = s_dir / f"I_nn_{variant['key']}.npy"
            if I_path.exists():
                records.append({'s': s,
                                'method': variant['method_name'],
                                'method_tex': variant['method_tex'],
                                'I_nn': np.load(I_path).astype(int)})
    return records


def write_selected_modes_csv(spec, records):
    """Long-format CSV: one row per (s, method, r), 0-based mode indices.

    The selected-mode sets are nested: for reduced dimension r, the first r
    entries of the ordered selection are used (as in the error evaluation).
    """
    path = Path(spec['results_dir']) / "selected_modes.csv"
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['experiment', 's', 'method', 'r',
                         'selected_modes_0based_in_selection_order'])
        for rec in records:
            for r in range(1, len(rec['I_nn']) + 1):
                writer.writerow([
                    spec['name'], rec['s'], rec['method'], r,
                    ' '.join(str(int(m)) for m in rec['I_nn'][:r])])
    print(f"saved {path}")


def write_selected_modes_tex(spec, records):
    """LaTeX (booktabs) table of the selected modes, 1-based indices."""
    path = Path(spec['results_dir']) / "selected_modes_table.tex"
    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{spec['tex_caption']}}}",
        rf"  \label{{{spec['tex_label']}}}",
        r"  \small",
        r"  \begin{tabular}{cll}",
        r"    \toprule",
        r"    $s$ & Method & Selected modes (in order of selection) \\",
        r"    \midrule",
    ]
    last_s = None
    for rec in records:
        s_cell = f"${rec['s']}$" if rec['s'] != last_s else ""
        if last_s is not None and rec['s'] != last_s:
            lines.append(r"    \midrule")
        last_s = rec['s']
        modes = ', '.join(str(int(m) + 1) for m in rec['I_nn'])
        lines.append(
            rf"    {s_cell} & {rec['method_tex']} & {modes} \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"saved {path}")


def write_errors_csv(spec, errors_by_s):
    """Long-format CSV of all reconstruction errors (includes POD)."""
    path = Path(spec['results_dir']) / "reconstruction_errors.csv"
    method_names = ([('qm', 'greedy-QM'), ('cm', 'greedy-CM'),
                     ('pod', 'POD (leading-r)')]
                    + [(v['key'], v['method_name'] +
                        (' (leading-r)' if v['leading'] else ' (selected)'))
                       for v in spec['smn_variants']])
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['experiment', 's', 'r', 'method',
                         'relative_reconstruction_error'])
        for s in spec['s_values']:
            data = errors_by_s.get(s)
            if data is None:
                continue
            rs = np.asarray(data['rs'])
            for key, name in method_names:
                for r, err in zip(rs, np.asarray(data[key], dtype=float)):
                    writer.writerow([spec['name'], s, int(r), name, err])
    print(f"saved {path}")


# %% #============================ Main driver ===============================#
def run_experiment(spec, load_data, device='cpu',
                   s_values=None, plot_only=False, force=False):
    """Run (or resume) the full sensitivity study for one experiment."""
    results_dir = Path(spec['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    requested = list(s_values) if s_values else list(spec['s_values'])

    X = None
    if not plot_only:
        for s in requested:
            print("\n" + "=" * 60)
            print(f"POOL SIZE s = {s}")
            npz_path = results_dir / f"s{s:03d}" / "errors.npz"
            models_exist = all(
                (results_dir / f"s{s:03d}" / f"model_{v['key']}.pth").exists()
                for v in spec['smn_variants'])
            if npz_path.exists() and models_exist and not force:
                print("    already complete; skipping (use --force to redo)")
                continue
            if X is None:
                X = load_data()
            run_for_s(spec, X, s, device, force)

    # ---- Aggregate whatever results exist and produce the deliverables ----
    errors_by_s = {}
    for s in spec['s_values']:
        npz_path = results_dir / f"s{s:03d}" / "errors.npz"
        if npz_path.exists():
            errors_by_s[s] = dict(np.load(npz_path))
        else:
            print(f"WARNING: no results for s={s} yet ({npz_path} missing)")

    if errors_by_s:
        plot_grid(spec, errors_by_s)
        write_errors_csv(spec, errors_by_s)
    records = collect_selected_modes(spec)
    if records:
        write_selected_modes_csv(spec, records)
        write_selected_modes_tex(spec, records)


def make_arg_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--s', type=int, nargs='+', default=None,
                        metavar='S',
                        help='restrict the run to these pool sizes '
                             '(default: all of 10 20 50 80)')
    parser.add_argument('--plot-only', action='store_true',
                        help='skip training/evaluation; regenerate the '
                             'figure, CSVs, and LaTeX table from saved '
                             'results')
    parser.add_argument('--force', action='store_true',
                        help='retrain and re-evaluate even if checkpoints '
                             'exist')
    return parser
