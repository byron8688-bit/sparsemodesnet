"""
Sensitivity study over the candidate pool size s and reduced dimension r
for the Advecting Gaussian Wave (linear transport) experiment.

Referee response: pool sizes s in {10, 20, 50, 80}, reduced dimensions
r = 1, ..., 10, methods greedy-QM, greedy-CM, SparseModesNet Pi2Net /
Pi3Net (selected and leading-r). All hyperparameters match
experiments/pulse.py; only s and r change.

Run from the experiments/ directory:
    python sensitivity_pulse.py                # full study (resumable)
    python sensitivity_pulse.py --s 10 20      # only these pool sizes
    python sensitivity_pulse.py --plot-only    # figure/tables from checkpoints
    python sensitivity_pulse.py --force        # retrain everything
"""

# %% Load modules
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

from examples.pulse import generate_advecting_pulse
from utils.sensitivity_common import run_experiment, make_arg_parser

SCRIPT_DIR = Path(__file__).parent
S_VALUES = [10, 20, 50, 80]
R_MAX = 10
DEVICE = 'cpu'


# %% #============================ Data loading ==============================#
def load_data():
    X, _, _ = generate_advecting_pulse(
        pulse_width=5.0e-4,
        pulse_shift=0.1,
        speed=5.0,
        final_time=0.15,
        n_time_samples=1000,
        n_space_samples=2**10
    )
    return X


# %% #================= SparseModesNet configurations ========================#
# Identical to experiments/pulse.py, with s and r as parameters.
def pi2_config(s, r, device):
    p = int(r**2)
    return {
        # Number of modes
        's': s, 'r': r, 'p': p,
        # Preprocessing
        'normalize_data': True, 'center': True, 'whiten': False,
        'normalize_type': 'minmax',
        # Architecture
        'hidden_units': [r, 500, p],  # PiNet
        'network_type': 'PiNetCCP',
        'poly_order': 2, 'num_polys': 1,
        'drop_linear': False, 'drop_constant': False,
        # Mode Selection Phase
        'lam0': 3.0, 'lasso_lr': 1e-3, 'lasso_lr_patience': 1000,
        'epsilon': 0.0005, 'lasso_epochs': 100, 'M': 12.0,
        'lasso_batch_size': 200, 'lasso_optimizer': 'Adam',
        'lasso_bias': True, 'max_no_change': 50, 'alpha': 1.0,
        'l1_only': False, 'full_z': False,
        # Decoder Phase
        'decoder_lr': 1.0e-2, 'decoder_lr_patience': 30,
        'decoder_epochs': 2000, 'decoder_batch_size': 200,
        'decoder_optimizer': 'Adam', 'decoder_momentum': 0.9,
        'decoder_bias': True,
        # General training
        'skip_sparse': False, 'weight_scale': 1.0, 'gamma': 1e-8,
        'reg_param': 1e-15, 'normalize_layer': 'last',
        'device': device,
        # Experiment Setup
        'label': "Advecting Pulse Sensitivity Pi2Net",
        'enable_logging': False,
    }


def pi3_config(s, r, device):
    return {
        # Number of modes
        's': s, 'r': r, 'p': 400,
        # Preprocessing
        'normalize_data': True, 'center': True, 'whiten': False,
        'normalize_type': 'minmax',
        # Architecture
        'hidden_units': [50, 600, 400],  # PiNet
        'network_type': 'PiNetCCP',
        'poly_order': 3, 'num_polys': 1,
        'drop_linear': False, 'drop_constant': False,
        # Mode Selection Phase
        'lam0': 3.0, 'lasso_lr': 1e-3, 'lasso_lr_patience': 1000,
        'epsilon': 0.0005, 'lasso_epochs': 100, 'M': 12.0,
        'lasso_batch_size': 200, 'lasso_optimizer': 'Adam',
        'lasso_bias': True, 'max_no_change': 50, 'alpha': 1.0,
        # Decoder Phase
        'decoder_lr': 1.0e-2, 'decoder_lr_patience': 30,
        'decoder_epochs': 2000, 'decoder_batch_size': 200,
        'decoder_optimizer': 'Adam', 'decoder_momentum': 0.9,
        'decoder_bias': True,
        # General training
        'skip_sparse': False, 'weight_scale': 1.0, 'gamma': 1e-8,
        'reg_param': 1e-15, 'normalize_layer': 'last',
        'device': device,
        # Experiment Setup
        'label': "Advecting Pulse Sensitivity Pi3Net",
        'enable_logging': False,
    }


def pi2_leading_config(s, r, device):
    cfg = pi2_config(s, r, device)
    cfg['skip_sparse'] = True
    cfg['I_nn'] = range(r)
    cfg['label'] = "Advecting Pulse Sensitivity Pi2Net Leading-r"
    return cfg


def pi3_leading_config(s, r, device):
    cfg = pi3_config(s, r, device)
    cfg['skip_sparse'] = True
    cfg['I_nn'] = range(r)
    cfg['label'] = "Advecting Pulse Sensitivity Pi3Net Leading-r"
    return cfg


# %% #========================= Experiment spec ==============================#
SPEC = {
    'name': 'pulse',
    'results_dir': SCRIPT_DIR / 'results' / 'pulse' / 'sensitivity',
    'figure_path': (SCRIPT_DIR / 'figures' / 'pulse'
                    / 'sensitivity_reconstruction_errors.pdf'),
    's_values': S_VALUES,
    'r_max': R_MAX,
    # Greedy regularizations, as in the eval loop of experiments/pulse.py
    'qm_reg': 1e-15,
    'cm_reg': 1e-12,
    'smn_variants': [
        {'key': 'pi2', 'leading': False, 'make_config': pi2_config,
         'method_name': 'SparseModesNet Pi2Net',
         'method_tex': r'$\Pi_2$-Net'},
        {'key': 'pi3', 'leading': False, 'make_config': pi3_config,
         'method_name': 'SparseModesNet Pi3Net',
         'method_tex': r'$\Pi_3$-Net'},
        {'key': 'pi2_lead', 'leading': True,
         'make_config': pi2_leading_config,
         'method_name': 'SparseModesNet Pi2Net',
         'method_tex': r'$\Pi_2$-Net (leading-$r$)'},
        {'key': 'pi3_lead', 'leading': True,
         'make_config': pi3_leading_config,
         'method_name': 'SparseModesNet Pi3Net',
         'method_tex': r'$\Pi_3$-Net (leading-$r$)'},
    ],
    # Line styles/colors matching figures/pulse/reconstruction_errors.pdf
    'plot_series': [
        {'key': 'qm', 'fmt': '--^', 'color': 'C0',
         'label': 'Greedy Quadratic Manifold'},
        {'key': 'cm', 'fmt': '--v', 'color': 'C1',
         'label': 'Greedy Cubic Manifold'},
        {'key': 'pi2', 'fmt': '-s', 'color': 'C2',
         'label': r'SparseModesNet $\Pi_2$-Net (selected)'},
        {'key': 'pi3', 'fmt': '-x', 'color': 'C3',
         'label': r'SparseModesNet $\Pi_3$-Net (selected)',
         'kwargs': {'mew': 4}},
        {'key': 'pi2_lead', 'fmt': ':s', 'color': 'C4',
         'label': r'SparseModesNet $\Pi_2$-Net (leading-r)',
         'kwargs': {'alpha': 0.8}},
        {'key': 'pi3_lead', 'fmt': ':x', 'color': 'C5',
         'label': r'SparseModesNet $\Pi_3$-Net (leading-r)',
         'kwargs': {'alpha': 0.8, 'mew': 4}},
    ],
    'legend_ncol': 3,
    'suptitle': None,
    'tex_caption': (
        "Modes selected by SparseModesNet for the linear transport problem "
        "for varying candidate pool sizes $s$ (mode indices are one-based; "
        "modes are listed in the order of selection, and for a reduced "
        "dimension $r \\le 10$ the first $r$ listed modes are used)."),
    'tex_label': 'tab:sensitivity_modes_pulse',
}


# %% #============================ Main script ===============================#
if __name__ == "__main__":
    args = make_arg_parser(
        "Sensitivity study (s, r) for the linear transport experiment."
    ).parse_args()

    print("Using device:", DEVICE)
    torch.manual_seed(42)

    run_experiment(SPEC, load_data, device=DEVICE, s_values=args.s,
                   plot_only=args.plot_only, force=args.force)


# %%
