"""Small out-of-core integration run through the public fit API."""

from pathlib import Path

import numpy as np
import torch

import sparsemodesnet as smn


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = SCRIPT_DIR / "results" / "isvd_0_500"
PHASE1_RESULTS_DIR = SCRIPT_DIR / "results" / "phase1_0_500"
OUTPUT_DIR = SCRIPT_DIR / "results" / "fit_test"
START_PHASE = "phase2"  # Change to "phase2" to reuse PHASE1_RESULTS_DIR.

# Set this to a cluster-local HDF5 path when the path recorded in the POD
# metadata is not valid.  None uses metadata.json's source_file.
SNAPSHOT_FILE = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# These settings exercise both phases; they are not intended to converge.
config_dict = {
    # Candidate and selected mode counts
    "s": 100,
    "r": 15,
    # Nonlinear correction dimension.  Keep this small for the first test
    # because the physical projection W has shape (p, state_dimension).
    "p": 16,
    # Artifact-backed data route
    "out_of_core": True,
    "artifact_dir": str(ARTIFACT_DIR),
    "snapshot_file": SNAPSHOT_FILE,
    "shuffle_batches": True,
    "num_workers": 0,
    "start_phase": START_PHASE,
    "phase1_results_dir": str(PHASE1_RESULTS_DIR),
    # Must agree with the preprocessing recorded by streaming_POD.py.
    "normalize_data": True,
    "center": True,
    "whiten": False,
    "normalize_type": "minmax",
    # Small Pi-Net used for the development run
    "hidden_units": [16, 32, 16],
    "network_type": "PiNetCCP",
    "poly_order": 3,
    "num_polys": 1,
    "drop_linear": False,
    "drop_constant": False,
    "normalize_layer": "last",
    # Phase 1 continuation and optimization
    "lam0": 15.0,
    "epsilon": 0.1,
    "M": 12.0,
    "alpha": 1.0,
    "lasso_lr": 1e-3,
    "lasso_lr_patience": 100,
    "lasso_lr_factor": 0.8,
    "lasso_epochs": 1,
    "lasso_batch_size": 20,
    "lasso_optimizer": "Adam",
    "lasso_momentum": 0.9,
    "lasso_bias": True,
    "max_no_change": 50,
    "max_iters": 20,
    "extra_modes": 0,
    "l1_only": False,
    "full_z": False,
    # Phase 2 optimization
    "decoder_lr": 1e-2,
    "decoder_lr_patience": 30,
    "decoder_lr_factor": 0.8,
    "decoder_epochs": 100,
    "decoder_batch_size": 10,
    "decoder_optimizer": "Adam",
    "decoder_momentum": 0.8,
    "decoder_bias": True,
    "reg_param": 1e-15,
    # General settings
    "device": DEVICE,
    "weight_scale": 1.0,
    "gamma": 1e-8,
    "activation": "identity",
    # Experiment metadata
    "label": "Challenge 1.1 Out-of-Core Fit Test",
    "enable_logging": False,
}


def main():
    config = smn.SparseModesNetConfig.from_dict(config_dict)

    decoder, selected_indices, omegas, path_history, rel_error, train_time = smn.fit(
        config=config, return_time=True
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "I_nn.npy", selected_indices)
    np.save(OUTPUT_DIR / "omegas.npy", omegas)
    np.save(
        OUTPUT_DIR / "path_history.npy",
        np.asarray(path_history, dtype=object),
        allow_pickle=True,
    )
    torch.save(decoder.state_dict(), OUTPUT_DIR / "decoder.pt")
    np.save(OUTPUT_DIR / "relative_error.npy", rel_error)
    np.save(OUTPUT_DIR / "training_time.npy", train_time)

    print(f"\nSelected mode indices: {selected_indices.tolist()}")
    print(f"Relative reconstruction error: {rel_error:.6e}")
    print(f"Saved test outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
