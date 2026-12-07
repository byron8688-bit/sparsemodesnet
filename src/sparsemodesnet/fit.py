import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sparsemodesnet.config import SparseModesNetConfig
from sparsemodesnet.linalg.pod import compute_pod_basis
from sparsemodesnet.linalg.lstsq import lstsq_l2
from sparsemodesnet.preprocess import preprocess
from sparsemodesnet.decoder_models.model import StateDecoder
from sparsemodesnet.dataset import PODReconDataset
from sparsemodesnet.artifacts import PODArtifacts
from sparsemodesnet.training.train import train_statedecoder
from sparsemodesnet.training.dense2sparse import dense2sparse
from .logging import _setup_experiment_logging, _log_experiment_info


def fit(
    X_np: np.ndarray | None = None,
    config: SparseModesNetConfig | None = None,
    return_time: bool = False,
) -> tuple:
    """Fit SparseModesNet in memory or from streaming-POD artifacts."""
    if config is None:
        raise ValueError("config is required")

    if config.data.out_of_core:
        if X_np is not None:
            raise ValueError("Do not pass X_np when config.data.out_of_core is enabled")
        return _fit_out_of_core(config, return_time=return_time)

    if X_np is None:
        raise ValueError("In-memory fit requires X_np")
    return _fit_in_memory(X_np, config, return_time=return_time)


def _fit_out_of_core(
    config: SparseModesNetConfig,
    return_time: bool = False,
) -> tuple:
    """Run both training phases without materializing the snapshot matrix."""
    artifact_dir = config.data.artifact_dir
    if artifact_dir is None:
        raise ValueError("Out-of-core fit requires data.artifact_dir")
    artifacts = PODArtifacts.load(artifact_dir, config)

    start_phase = config.data.start_phase.lower()
    if start_phase == "phase1":
        if config.sparsity.skip_sparse:
            raise NotImplementedError(
                "Skipping mode selection is not implemented for out-of-core fit"
            )
        print(
            f"\n=== SparseModesNet (out-of-core Phase 1) on "
            f"{config.experiment.label}: s={config.s}, r={config.r} ==="
        )
        start = time.perf_counter()
        I_nn, omegas, path_history = dense2sparse(config=config)
        _synchronize(config.training.device)
        selection_time = time.perf_counter() - start
        if config.data.phase1_results_dir is not None:
            _save_phase1_results(
                config.data.phase1_results_dir,
                I_nn,
                omegas,
                path_history,
                selection_time,
                artifacts,
                config,
            )
    elif start_phase == "phase2":
        if config.data.phase1_results_dir is None:
            raise ValueError("Phase 2 resume requires data.phase1_results_dir")
        I_nn, omegas, path_history = _load_phase1_results(
            config.data.phase1_results_dir
        )
        selection_time = 0.0
        print(f"Loaded Phase 1 results from: {config.data.phase1_results_dir}")
    else:
        raise ValueError("data.start_phase must be 'phase1' or 'phase2'")

    I_nn = np.asarray(I_nn, dtype=np.int64)
    if I_nn.ndim != 1 or I_nn.size == 0:
        raise ValueError("Phase 1 selected no modes")
    if I_nn.min() < 0 or I_nn.max() >= config.s:
        raise ValueError("Phase 1 selected an index outside the candidate modes")

    print(f"\n=== SparseModesNet (out-of-core Phase 2): r={I_nn.size} ===")
    start = time.perf_counter()
    U_np = artifacts.load_basis(I_nn)
    U_tensor = torch.from_numpy(U_np).to(config.training.device, dtype=torch.float64)
    decoder = _create_state_decoder(U_tensor, config)

    dataset = artifacts.dataset(
        batch_size=config.training.decoder_batch_size,
        pod_indices=I_nn,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=config.data.num_workers,
    )
    try:
        if config.network.network_type not in ("QM", "CM"):
            train_statedecoder(
                model=decoder,
                dataloader=dataloader,
                num_epochs=config.training.decoder_epochs,
                lr=config.training.decoder_lr,
                lr_patience=config.training.decoder_lr_patience,
                lr_factor=config.training.decoder_lr_factor,
                momentum=config.training.decoder_momentum,
                optimizer=config.training.decoder_optimizer,
                device=config.training.device,
            )

        _update_nonlinear_weight_streaming(decoder, dataloader, artifacts, I_nn, config)
        _synchronize(config.training.device)
        decoder_time = time.perf_counter() - start
        rel_error, rel_error_linear = _evaluate_streaming(
            decoder, dataloader, artifacts, config.training.device
        )
    finally:
        dataset.close()

    print(f"Selected {I_nn.size} modes out of {config.s}")
    print(f"Selected mode indices: {I_nn.tolist()}")
    print(f"Final relative reconstruction error: {rel_error:.6e}")
    print(f"Relative linear reconstruction error: {rel_error_linear:.6e}")

    train_time = selection_time + decoder_time
    if return_time:
        print(
            f"Training time: mode selection {selection_time:.3f} s + "
            f"decoder {decoder_time:.3f} s = {train_time:.3f} s"
        )
        return decoder, I_nn, omegas, path_history, rel_error, train_time
    return decoder, I_nn, omegas, path_history, rel_error


def _save_phase1_results(
    results_dir: str | Path,
    I_nn: np.ndarray,
    omegas: np.ndarray,
    path_history: list,
    selection_time: float,
    artifacts: PODArtifacts,
    config: SparseModesNetConfig,
) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / "I_nn.npy", np.asarray(I_nn, dtype=np.int64))
    np.save(results_dir / "omegas.npy", omegas)
    np.save(
        results_dir / "path_history.npy",
        np.asarray(path_history, dtype=object),
        allow_pickle=True,
    )
    metadata = {
        "artifact_dir": str(artifacts.directory.resolve()),
        "snapshot_count": artifacts.snapshot_count,
        "data_range": [artifacts.data_start, artifacts.data_stop],
        "s": config.s,
        "r": config.r,
        "p": config.p,
        "selection_time": selection_time,
    }
    with (results_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")
    print(f"Saved Phase 1 results to: {results_dir}")


def _load_phase1_results(
    results_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, list]:
    results_dir = Path(results_dir)
    I_nn = np.load(results_dir / "I_nn.npy")
    omegas = np.load(results_dir / "omegas.npy")
    path_history = np.load(
        results_dir / "path_history.npy", allow_pickle=True
    ).tolist()
    return I_nn, omegas, path_history


def _create_state_decoder(
    pod_basis: torch.Tensor, config: SparseModesNetConfig
) -> StateDecoder:
    return StateDecoder(
        pod_basis=pod_basis,
        mapping_dim=config.p,
        hidden_units=config.network.hidden_units,
        gamma=config.training.gamma,
        weight_scale=config.training.weight_scale,
        network_type=config.network.network_type,
        poly_order=config.network.poly_order,
        num_polys=config.network.num_polys,
        drop_linear=config.network.drop_linear,
        drop_constant=config.network.drop_constant,
        normalize=config.network.normalize_layer,
        bias=config.training.decoder_bias,
        activation=config.training.activation,
        dtype=torch.float64,
    ).to(config.training.device)


def _nonlinear_feature_svd(
    decoder: StateDecoder,
    artifacts: PODArtifacts,
    mode_indices: np.ndarray,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(artifacts.z_path, mmap_mode="r")
    selected_z = np.array(z[mode_indices, :].T, dtype=np.float64, order="C")
    feature_count = decoder.W.shape[0]
    features = np.empty((artifacts.snapshot_count, feature_count), dtype=np.float64)

    decoder.eval()
    with torch.no_grad():
        for start in range(0, artifacts.snapshot_count, batch_size):
            stop = min(start + batch_size, artifacts.snapshot_count)
            z_batch = torch.from_numpy(selected_z[start:stop]).to(
                device, dtype=torch.float64
            )
            features[start:stop] = decoder.nonlinear_features(z_batch).cpu().numpy()

    return np.linalg.svd(features, full_matrices=False)


def _update_nonlinear_weight_streaming(
    decoder: StateDecoder,
    dataloader: DataLoader,
    artifacts: PODArtifacts,
    mode_indices: np.ndarray,
    config: SparseModesNetConfig,
) -> None:
    """Solve the final ridge regression with an SVD and streamed residuals."""
    q, singular_values, vt = _nonlinear_feature_svd(
        decoder,
        artifacts,
        mode_indices,
        config.training.decoder_batch_size,
        config.training.device,
    )
    reduced_rank = singular_values.size
    if reduced_rank > decoder.W.shape[0]:
        raise ValueError("Nonlinear feature SVD has an invalid rank")

    decoder.eval()
    offset = 0
    with torch.no_grad():
        decoder.W.zero_()
        accumulator = decoder.W[:reduced_rank]
        for z_batch, x_batch in dataloader:
            batch_count = z_batch.shape[0]
            z_batch = z_batch.to(config.training.device, dtype=torch.float64)
            x_batch = x_batch.to(config.training.device, dtype=torch.float64)
            residual = x_batch - z_batch @ decoder.U_r.T
            q_batch = torch.from_numpy(
                np.ascontiguousarray(q[offset : offset + batch_count])
            ).to(config.training.device, dtype=torch.float64)
            accumulator.addmm_(q_batch.T, residual)
            offset += batch_count

        if offset != artifacts.snapshot_count:
            raise RuntimeError("Phase 2 loader did not visit every snapshot")

        ridge_filter = singular_values / (
            singular_values**2 + config.training.reg_param**2
        )
        transform = torch.from_numpy(vt.T * ridge_filter[None, :]).to(
            config.training.device, dtype=torch.float64
        )
        column_block = 8192
        for start in range(0, decoder.W.shape[1], column_block):
            stop = min(start + column_block, decoder.W.shape[1])
            source = accumulator[:, start:stop].clone()
            decoder.W[:, start:stop].copy_(transform @ source)


def _evaluate_streaming(
    decoder: StateDecoder,
    dataloader: DataLoader,
    artifacts: PODArtifacts,
    device: str,
) -> tuple[float, float]:
    scale = torch.from_numpy(np.array(np.load(artifacts.scale_path))).to(
        device, dtype=torch.float64
    )
    offset = torch.from_numpy(
        np.array(np.load(artifacts.mean_path)) + np.array(np.load(artifacts.shift_path))
    ).to(device, dtype=torch.float64)

    error_squared = 0.0
    linear_error_squared = 0.0
    data_norm_squared = 0.0
    decoder.eval()
    with torch.no_grad():
        for z_batch, x_batch in dataloader:
            z_batch = z_batch.to(device, dtype=torch.float64)
            x_batch = x_batch.to(device, dtype=torch.float64)
            x_hat, x_linear, _ = decoder(z_batch)
            error_squared += torch.sum(((x_batch - x_hat) * scale) ** 2).item()
            linear_error_squared += torch.sum(
                ((x_batch - x_linear) * scale) ** 2
            ).item()
            x_raw = x_batch * scale + offset
            data_norm_squared += torch.sum(x_raw**2).item()

    rel_error = np.sqrt(error_squared / data_norm_squared)
    rel_error_linear = np.sqrt(linear_error_squared / data_norm_squared)
    return float(rel_error), float(rel_error_linear)


def _fit_in_memory(
    X_np: np.ndarray,
    config: SparseModesNetConfig,
    return_time: bool = False,
) -> tuple:
    """
    Main driver function using configuration object.

    Parameters
    ----------
    X_np : np.ndarray, shape (d, n)
        Data matrix
    config : SparseModesNetConfig
        Complete configuration object
    return_time : bool, optional
        If True, the wall-clock training time (seconds) is appended to the
        returned tuple. It is the sum of the sparse mode selection stage and
        the decoder training stage (POD and preprocessing are excluded).

    Returns
    -------
    model : SparseModesNet or StateDecoder
        Trained model
    I_nn : np.ndarray or None
        Selected mode indices
    omegas : np.ndarray
        Mode weights
    path_history : dict
        Training/selection history
    rel_error : float
        Relative reconstruction error
    train_time : float
        Only returned if ``return_time`` is True
    """
    # Setup logging
    if config.experiment.enable_logging:
        logger, _ = _setup_experiment_logging(
            experiment_name=config.experiment.label.lower().replace(" ", "_"),
            logs_dir=config.experiment.logs_dir,
        )
        _log_experiment_info(logger, X_np, config)

    try:
        # Preprocess data if needed
        X_proc = preprocess(X_np.astype(np.float64), config)

        # Compute POD basis and coefficients
        U_np, _, _ = compute_pod_basis(X_proc, s=config.s)

        # Mode selection
        if config.sparsity.skip_sparse:
            print("Skipping mode selection.")

            if config.training.I_nn is None:
                print("Training decoder using leading " f"{config.r} modes.")
                I_nn = list(range(config.r))
            else:
                print(
                    "Selected modes are given. Hence, training decoder using "
                    f"the modes {config.training.I_nn}."
                )
                I_nn = config.training.I_nn

            omegas, path_history = None, None
            selection_time = 0.0
        else:
            print(
                f"\n=== SparseModesNet (Mode Selection) on "
                f"{config.experiment.label}: d={X_proc.shape[0]},"
                f" n={X_np.shape[1]}, s={config.s} ==="
            )

            # Compute the input (reduced) data
            Z_np = U_np.T.dot(X_proc)
            U_tensor = torch.from_numpy(U_np).to(
                config.training.device,
                dtype=(
                    torch.float64
                    if config.training.device in ["cpu", "cuda"]
                    else torch.float32
                ),
            )

            # Run dense-to-sparse mode selection
            t_sel = time.perf_counter()
            I_nn, omegas, path_history = dense2sparse(X_proc, Z_np, U_tensor, config)
            _synchronize(config.training.device)
            selection_time = time.perf_counter() - t_sel

        # Convert I_nn to np.array
        I_nn = I_nn if isinstance(I_nn, np.ndarray) else np.array(I_nn)

        # Adjust and fix the selected modes
        r = len(I_nn)
        if r == 0:
            raise ValueError(
                "No modes selected. Please check your input data and parameters."
            )

        # Train decoder with selected modes
        U_np = U_np[:, I_nn]
        X_pp = config.preprocessing.forward(X_np)
        Z_pp = U_np.T.dot(X_pp)

        # Ensure consistent data types based on device
        target_dtype = (
            np.float64 if config.training.device in ["cpu", "cuda"] else np.float32
        )
        if U_np.dtype != target_dtype:
            U_np = U_np.astype(target_dtype)
        if X_pp.dtype != target_dtype:
            X_pp = X_pp.astype(target_dtype)
        if Z_pp.dtype != target_dtype:
            Z_pp = Z_pp.astype(target_dtype)

        U_tensor = torch.from_numpy(U_np).to(
            config.training.device,
            dtype=(
                torch.float64
                if config.training.device in ["cpu", "cuda"]
                else torch.float32
            ),
        )

        t_dec = time.perf_counter()
        if config.network.network_type == "QM":
            residual = X_pp - U_np @ Z_pp
            Z_quad_pp = _quadratic_mapping_numpy(Z_pp.T).T
            W_nn_T, _ = lstsq_l2(
                Z_quad_pp.T, residual.T, reg_magnitude=config.training.reg_param
            )
            W_nn = W_nn_T.T
            decoder_time = time.perf_counter() - t_dec
            X_hat_np = U_np @ Z_pp + W_nn @ Z_quad_pp
            decoder = lambda z: U_np @ z + W_nn @ _quadratic_mapping_numpy(z.T).T
        elif config.network.network_type == "CM":
            residual = X_pp - U_np @ Z_pp
            Z_cubic_pp = _cubic_mapping_numpy(Z_pp.T).T
            W_nn_T, _ = lstsq_l2(
                Z_cubic_pp.T, residual.T, reg_magnitude=config.training.reg_param
            )
            W_nn = W_nn_T.T
            decoder_time = time.perf_counter() - t_dec
            X_hat_np = U_np @ Z_pp + W_nn @ Z_cubic_pp
            decoder = lambda z: U_np @ z + W_nn @ _cubic_mapping_numpy(z.T).T
        else:
            print(f"\n→ Training decoder model with {r} selected modes ...")
            decoder = StateDecoder(
                pod_basis=U_tensor,
                mapping_dim=config.p,
                hidden_units=config.network.hidden_units,
                gamma=config.training.gamma,
                weight_scale=config.training.weight_scale,
                network_type=config.network.network_type,
                poly_order=config.network.poly_order,
                num_polys=config.network.num_polys,
                drop_linear=config.network.drop_linear,
                drop_constant=config.network.drop_constant,
                normalize=config.network.normalize_layer,
                bias=config.training.decoder_bias,
                activation=config.training.activation,
                dtype=(
                    torch.float64
                    if config.training.device in ["cpu", "cuda"]
                    else torch.float32
                ),
            )

            dataset_full = PODReconDataset(
                Z_np=Z_pp,
                X_np=X_pp,
                type=(
                    "float64"
                    if config.training.device in ["cpu", "cuda"]
                    else "float32"
                ),
            )
            dataloader_full = DataLoader(
                dataset_full,
                batch_size=config.training.decoder_batch_size,
                shuffle=False,
                drop_last=False,
            )

            train_statedecoder(
                model=decoder,
                dataloader=dataloader_full,
                num_epochs=config.training.decoder_epochs,
                lr=config.training.decoder_lr,
                lr_patience=config.training.decoder_lr_patience,
                lr_factor=config.training.decoder_lr_factor,
                momentum=config.training.decoder_momentum,
                optimizer=config.training.decoder_optimizer,
                device=config.training.device,
            )

            X_pp_tensor = torch.from_numpy(X_pp.T).to(
                config.training.device,
                dtype=(
                    torch.float64
                    if config.training.device in ["cpu", "cuda"]
                    else torch.float32
                ),
            )
            Z_pp_tensor = torch.from_numpy(Z_pp.T).to(
                config.training.device,
                dtype=(
                    torch.float64
                    if config.training.device in ["cpu", "cuda"]
                    else torch.float32
                ),
            )
            decoder.eval()
            with torch.no_grad():
                # Retrain the weight of the nonlinear mapping
                _, X_hat_lin_tensor, N_out_tensor = decoder(Z_pp_tensor)
                resid = X_pp_tensor - X_hat_lin_tensor
                decoder.update_nonlinear_weight(
                    resid, N_out_tensor, config.training.reg_param
                )
                _synchronize(config.training.device)
                decoder_time = time.perf_counter() - t_dec

                # Evaluate the final model
                X_hat_tensor, _, _ = decoder(Z_pp_tensor)
                X_hat_np = X_hat_tensor.cpu().numpy().T

        X_eval = config.preprocessing.backward(X_hat_np)
        error = np.linalg.norm(X_np - X_eval, "fro")
        X_np_norm = np.linalg.norm(X_np, "fro")
        rel_error = error / X_np_norm

        print(f"Selected {len(I_nn)} modes out of {config.s}")
        print(f"Selected modes indices: {I_nn.tolist()}")
        print(
            f"Final relative reconstruction error: "
            f"||X - X_hat||_F / ||X||_F = {rel_error:.6e}"
        )

        # Linear reconstruction error for selected modes
        if r > 0:
            error_linear = np.linalg.norm(X_np - U_np @ (U_np.T @ X_np), "fro")
            rel_error_linear = error_linear / X_np_norm
            print(
                f"Relative linear reconstruction error using "
                f"only selected modes: "
                f"{rel_error_linear:.6e}"
            )

        train_time = selection_time + decoder_time
        if return_time:
            print(
                f"Training time: mode selection {selection_time:.3f} s + "
                f"decoder {decoder_time:.3f} s = {train_time:.3f} s"
            )

        if config.experiment.enable_logging:
            logger.info("=" * 50)
            logger.info(f"Experiment completed successfully!")
            logger.info(f"Selected {len(I_nn)} modes out of {config.s}")
            logger.info(f"Selected modes indices: {I_nn.tolist()}")
            logger.info(f"Final relative error: {rel_error:.6e}")
            logger.info(
                f"Training time: mode selection {selection_time:.3f} s"
                f" + decoder {decoder_time:.3f} s = {train_time:.3f} s"
            )

        if return_time:
            return decoder, I_nn, omegas, path_history, rel_error, train_time
        return decoder, I_nn, omegas, path_history, rel_error

    finally:
        # Note: logging cleanup would happen here if needed
        pass


def _synchronize(device):
    """Wait for queued GPU work so wall-clock timers cover the actual work."""
    device = str(device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _quadratic_mapping_numpy(x):
    """
    Numpy version - must match the torch version exactly!
    """
    if x.ndim == 1:
        n = x.shape[0]
        i_indices, j_indices = np.tril_indices(n)
        result = x[i_indices] * x[j_indices]
        return result
    else:
        _, n = x.shape
        i_indices, j_indices = np.tril_indices(n)
        result = x[:, i_indices] * x[:, j_indices]
        return result


def _cubic_mapping_numpy(x):
    """
    Fast vectorized computation of unique cubic terms x ⊗ x ⊗ x (NumPy version).
    Uses meshgrid for efficient index generation.

    Args:
        x: np.ndarray of shape (batch_size, n) or (n,)

    Returns:
        np.ndarray of shape (batch_size, n*(n+1)*(n+2)//6) or (n*(n+1)*(n+2)//6,)
    """
    if x.ndim == 1:
        n = x.shape[0]
        # Create meshgrid for all combinations
        i_range = np.arange(n)
        i_grid, j_grid, k_grid = np.meshgrid(i_range, i_range, i_range, indexing="ij")

        # Keep only upper triangular combinations (i ≤ j ≤ k)
        mask = (i_grid <= j_grid) & (j_grid <= k_grid)
        i_indices = i_grid[mask]
        j_indices = j_grid[mask]
        k_indices = k_grid[mask]

        # Compute cubic products
        result = x[i_indices] * x[j_indices] * x[k_indices]
        return result
    else:
        batch_size, n = x.shape
        # Create meshgrid for all combinations
        i_range = np.arange(n)
        i_grid, j_grid, k_grid = np.meshgrid(i_range, i_range, i_range, indexing="ij")

        # Keep only upper triangular combinations (i ≤ j ≤ k)
        mask = (i_grid <= j_grid) & (j_grid <= k_grid)
        i_indices = i_grid[mask]
        j_indices = j_grid[mask]
        k_indices = k_grid[mask]

        # Compute cubic products for all batches
        result = x[:, i_indices] * x[:, j_indices] * x[:, k_indices]
        return result
