"""
Sensitivity study over the candidate pool size s and reduced dimension r
for the AMR-Wind 3D Channel Flow (wall-normal velocity w) experiment.

Referee response: pool sizes s in {10, 20, 50, 80}, reduced dimensions
r = 1, ..., 10, methods greedy-QM, greedy-CM, SparseModesNet Pi3Net
(selected and leading-r). All hyperparameters match
experiments/amr3Dchannel_w.py; only s and r change.

Run from the experiments/ directory:
    python sensitivity_amr3Dchannel_w.py             # full study (resumable)
    python sensitivity_amr3Dchannel_w.py --s 10 20   # only these pool sizes
    python sensitivity_amr3Dchannel_w.py --plot-only # figure/tables only
    python sensitivity_amr3Dchannel_w.py --force     # retrain everything
"""

# %% Load modules
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

from utils.channel_data_source import ChannelDataSource
from utils.sensitivity_common import run_experiment, make_arg_parser

SCRIPT_DIR = Path(__file__).parent
S_VALUES = [10, 20, 50, 80]
R_MAX = 10
DEVICE = 'cpu'
WHICH_VELOCITY = 'w'
HFNAME = SCRIPT_DIR.parent.parent / "Data" / "nrel" / \
    "channel_5200_data_0_10000.h5"


# %% #============================ Data loading ==============================#
def load_data():
    ds = ChannelDataSource(
        hfname=str(HFNAME),
        subsample=[1, 1, 1],
        y_slice=96,
        no_pressure=True,
        which_velocity=WHICH_VELOCITY  # <- select 'w' velocity
    )
    return ds.get_matrix(snapshot_range=slice(0, 1000))


# %% #================= SparseModesNet configurations ========================#
# Identical to experiments/amr3Dchannel_w.py, with s and r as parameters.
def pi3_config(s, r, device):
    return {
        # Number of modes
        's': s, 'r': r, 'p': 624,
        # Preprocessing
        'normalize_data': True, 'center': True, 'whiten': False,
        'normalize_type': 'minmax',
        # Architecture
        'hidden_units': [64, 720, 624],  # PiNet
        'network_type': 'PiNetCCP',
        'poly_order': 3, 'num_polys': 1,
        'drop_linear': False, 'drop_constant': False,
        # Mode Selection Phase
        'lam0': 10.0, 'lasso_lr': 1e-3, 'lasso_lr_patience': 1000,
        'epsilon': 0.1, 'lasso_epochs': 100, 'M': 12.0,
        'lasso_batch_size': 200, 'lasso_optimizer': 'Adam',
        'lasso_bias': True, 'max_no_change': 50, 'alpha': 1.0,
        # Decoder Phase
        'decoder_lr': 1.0e-2, 'decoder_lr_patience': 50,
        'decoder_epochs': 2000, 'decoder_batch_size': 200,
        'decoder_optimizer': 'Adam', 'decoder_momentum': 0.9,
        'decoder_bias': True,
        # General training
        'skip_sparse': False, 'weight_scale': 1.0, 'gamma': 1e-8,
        'reg_param': 1e-15, 'normalize_layer': 'last',
        'device': device,
        # Experiment Setup
        'label': "Wall-Normal 3D Channel Flow Sensitivity Pi3Net",
        'enable_logging': False,
    }


def pi3_leading_config(s, r, device):
    cfg = pi3_config(s, r, device)
    cfg['skip_sparse'] = True
    cfg['I_nn'] = range(r)
    # Matches the leading-r block of experiments/amr3Dchannel_w.py
    cfg['lam0'] = 3.0
    cfg['epsilon'] = 0.0005
    cfg['label'] = "Wall-Normal 3D Channel Flow Sensitivity Pi3Net Leading-r"
    return cfg


# %% #========================= Experiment spec ==============================#
SPEC = {
    'name': 'amr3Dchannel_w',
    'results_dir': (SCRIPT_DIR / 'results' / 'amr3Dchannel' / 'w'
                    / 'sensitivity'),
    'figure_path': (SCRIPT_DIR / 'figures' / 'amr3Dchannel' / 'w'
                    / 'sensitivity_reconstruction_errors.pdf'),
    's_values': S_VALUES,
    'r_max': R_MAX,
    # Greedy regularizations, as in the eval loop of amr3Dchannel_w.py
    'qm_reg': 1e-2,
    'cm_reg': 1e-2,
    'smn_variants': [
        {'key': 'pi3', 'leading': False, 'make_config': pi3_config,
         'method_name': 'SparseModesNet Pi3Net',
         'method_tex': r'$\Pi_3$-Net'},
        {'key': 'pi3_lead', 'leading': True,
         'make_config': pi3_leading_config,
         'method_name': 'SparseModesNet Pi3Net',
         'method_tex': r'$\Pi_3$-Net (leading-$r$)'},
    ],
    # Line styles/colors matching figures/amr3Dchannel/w/
    # reconstruction_errors.pdf
    'plot_series': [
        {'key': 'qm', 'fmt': '--^', 'color': 'C0',
         'label': 'Greedy Quadratic Manifold'},
        {'key': 'cm', 'fmt': '--v', 'color': 'C1',
         'label': 'Greedy Cubic Manifold'},
        {'key': 'pi3', 'fmt': '-x', 'color': 'C2',
         'label': r'SparseModesNet $\Pi_3$-Net (selected)',
         'kwargs': {'mew': 4}},
        {'key': 'pi3_lead', 'fmt': ':x', 'color': 'C3',
         'label': r'SparseModesNet $\Pi_3$-Net (leading-r)',
         'kwargs': {'alpha': 0.8, 'mew': 4}},
    ],
    'legend_ncol': 2,
    'suptitle': 'Wall-Normal Velocity',
    'tex_caption': (
        "Modes selected by SparseModesNet ($\\Pi_3$-Net) for the "
        "wall-normal velocity of the turbulent channel flow for varying "
        "candidate pool sizes $s$ (mode indices are one-based; modes are "
        "listed in the order of selection, and for a reduced dimension "
        "$r \\le 10$ the first $r$ listed modes are used)."),
    'tex_label': 'tab:sensitivity_modes_channel_w',
}


# %% #============================ Main script ===============================#
if __name__ == "__main__":
    args = make_arg_parser(
        "Sensitivity study (s, r) for the channel flow (wall-normal w)."
    ).parse_args()

    print("Using device:", DEVICE)
    torch.manual_seed(42)

    run_experiment(SPEC, load_data, device=DEVICE, s_values=args.s,
                   plot_only=args.plot_only, force=args.force)
