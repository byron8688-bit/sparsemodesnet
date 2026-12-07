from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sparsemodesnet.decoder_models.model import SparseModesNet
from sparsemodesnet.dataset import PODReconDataset
from sparsemodesnet.artifacts import PODArtifacts
from sparsemodesnet.config import SparseModesNetConfig
from sparsemodesnet.training.train import train_sparsemodesnet


def dense2sparse(
    X_np: np.ndarray | None = None,
    Z_np: np.ndarray | None = None,
    U_tensor: torch.Tensor | None = None,
    config: SparseModesNetConfig | None = None,
    *,
    artifact_dir: str | Path | None = None,
):
    """Dispatch Phase 1 to the in-memory or artifact-backed backend."""
    if config is None:
        raise ValueError("config is required")

    use_out_of_core = config.data.out_of_core or artifact_dir is not None
    if use_out_of_core:
        if any(value is not None for value in (X_np, Z_np, U_tensor)):
            raise ValueError("Do not pass X_np, Z_np, or U_tensor with artifact_dir")
        resolved_artifact_dir = artifact_dir or config.data.artifact_dir
        if resolved_artifact_dir is None:
            raise ValueError("Out-of-core training requires data.artifact_dir")
        return dense2sparse_out_of_core(Path(resolved_artifact_dir), config)

    if X_np is None or Z_np is None or U_tensor is None:
        raise ValueError("In-memory training requires X_np, Z_np, and U_tensor")

    return _dense2sparse_in_memory(X_np, Z_np, U_tensor, config)


def dense2sparse_out_of_core(
    artifact_dir: Path,
    config: SparseModesNetConfig,
):
    """Run artifact-backed Phase 1 training without materializing all of X."""
    artifacts = PODArtifacts.load(artifact_dir, config)
    dataset = artifacts.dataset(
        pod_rank=config.s,
        batch_size=config.training.lasso_batch_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=config.data.shuffle_batches,
        num_workers=config.data.num_workers,
    )

    u_array = artifacts.load_basis(np.arange(config.s, dtype=np.int64))
    U_tensor = torch.from_numpy(u_array).to(
        config.training.device,
        dtype=torch.float64,
    )

    print(
        "\n=== Dense-To-Sparse (out-of-core) ===\n"
        f"Artifacts: {artifact_dir}\n"
        f"Snapshots: {artifacts.snapshot_count}\n"
        f"Contiguous batches: {len(dataset)} "
        f"(batch size {config.training.lasso_batch_size})"
    )
    try:
        return _dense2sparse_from_loader(dataloader, U_tensor, config)
    finally:
        dataset.close()


def _dense2sparse_in_memory(
    X_np: np.ndarray,
    Z_np: np.ndarray,
    U_tensor: torch.Tensor,
    config: SparseModesNetConfig,
):
    """Create the original in-memory loader and run Phase 1."""
    dataset_full = PODReconDataset(
        Z_np=Z_np,
        X_np=X_np,
        type=("float64" if config.training.device in ["cpu", "cuda"] else "float32"),
    )
    dataloader_full = DataLoader(
        dataset_full,
        batch_size=config.training.lasso_batch_size,
        shuffle=True,
    )
    return _dense2sparse_from_loader(dataloader_full, U_tensor, config)


def _dense2sparse_from_loader(
    dataloader,
    U_tensor: torch.Tensor,
    config: SparseModesNetConfig,
):
    """Run the shared dense-to-sparse continuation path."""
    print("\n=== Dense-To-Sparse (default) λ-Path ===")

    # Initialize the regularization path
    lam = config.sparsity.lam0
    path_history = []
    iter_count = 0

    # Initialize the SparseModesNet model
    SPN = SparseModesNet(
        pod_basis=U_tensor,
        mapping_dim=config.p,
        hidden_units=config.network.hidden_units,
        M=config.sparsity.M,
        lam=lam,
        gamma=config.training.gamma,
        alpha=config.sparsity.alpha,
        network_type=config.network.network_type,
        poly_order=config.network.poly_order,
        num_polys=config.network.num_polys,
        drop_linear=config.network.drop_linear,
        drop_constant=config.network.drop_constant,
        normalize=config.network.normalize_layer,
        bias=config.training.lasso_bias,
        activation=config.training.activation,
        full_z=config.training.full_z,
        dtype=(
            torch.float64
            if config.training.device in ["cpu", "cuda"]
            else torch.float32
        ),
    )

    # Define the storage for omegas
    with torch.no_grad():
        omegas = SPN.omega.detach().cpu().numpy().reshape(-1, 1)

    # Add tracking variables before the while loop
    prev_num_selected = None
    no_change_iterations = 0

    while True:
        iter_count += 1
        print(f"\n-- Path iteration {iter_count}, λ = {lam:.3e}")

        # Traing the SparseModesNet model for the current λ
        omega_, nonzero_idxs, num_selected, history, exit_flag = train_sparsemodesnet(
            model=SPN,
            dataloader=dataloader,
            num_epochs=config.training.lasso_epochs,
            lr=config.training.lasso_lr,
            lr_patience=config.training.lasso_lr_patience,
            lr_factor=config.training.lasso_lr_factor,
            optimizer=config.training.lasso_optimizer,
            momentum=config.training.lasso_momentum,
            max_num_modes=config.r,
            l1_only=config.training.l1_only,
            extra_modes=config.training.extra_modes,
            device=config.training.device,
        )

        # Check for convergence based on number of selected modes
        if prev_num_selected is None:
            prev_num_selected = num_selected
            no_change_iterations = 0
        elif num_selected == prev_num_selected:
            no_change_iterations += 1
            print(
                f"Number of selected modes unchanged for {no_change_iterations}"
                f" consecutive iterations."
            )
        else:
            prev_num_selected = num_selected
            no_change_iterations = 0

        # Store current omegas
        omegas = np.concatenate((omegas, omega_.reshape(-1, 1)), axis=1)

        if exit_flag:
            break

        # Break if number of selected modes hasn't changed for several iterations
        if no_change_iterations >= config.training.max_no_change:
            print(
                f"Number of selected modes unchanged for set limit of "
                f"{config.training.max_no_change} "
                f"consecutive iterations. Assuming convergence."
            )
            break

        path_history.append(
            {
                "lambda": lam,
                "nonzero_count": num_selected,
                "selected_idxs": nonzero_idxs.copy(),
                "l1_b": np.mean(history["l1_b"]),
            }
        )

        print(f"  → at λ={lam:.3e}: r(λ)={num_selected}")
        print(f"  → selected modes: {nonzero_idxs.tolist()}")

        lam *= 1.0 + config.sparsity.epsilon
        SPN.lam = lam  # Update model's lambda

        if iter_count >= config.sparsity.max_iters:
            print(
                f"Reached max_iters={config.sparsity.max_iters} "
                f"on λ-path; stopping early.\n"
            )
            break

    # Select the modes with the highest final weights
    # Find the last index where nonzero count >= config.r (loop from end)
    last_valid_idx = -1
    for i in range(omegas.shape[1] - 1, -1, -1):
        nonzero_count = np.count_nonzero(omegas[:, i])
        if nonzero_count >= config.r:
            last_valid_idx = i
            break

    if last_valid_idx == -1:
        # If no column has enough nonzero values, use the last column
        last_valid_idx = omegas.shape[1] - 1
        print(
            f"Warning: No column has >= {config.r} nonzero values."
            " Using last column."
        )

    # Select modes based on the identified column
    if config.sparsity.selection_method == "weight":
        I_nn = np.argsort(np.abs(omegas[:, last_valid_idx]))[::-1][: config.r]
    elif config.sparsity.selection_method == "leading":
        I_nn = np.where(np.abs(omegas[:, last_valid_idx]) > 0)[0][: config.r]
    else:
        raise ValueError(
            f"Unknown selection method: "
            f"{config.sparsity.selection_method}."
            f" Supported methods are 'weight' and 'leading'."
        )

    print(f"\nFinal selected modes (indices): {I_nn.tolist()}")

    return I_nn, omegas, path_history
