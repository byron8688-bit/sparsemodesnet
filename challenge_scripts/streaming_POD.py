"""Build a truncated POD basis from the Challenge 1.1 snapshots.

The full snapshot matrix is never materialized.  The file is read three times:

1. compute SparseModesNet preprocessing statistics;
2. update a batch-incremental, truncated SVD;
3. compute the fixed-basis POD coordinates Z = U_s.T @ X_processed.

The saved arrays are deliberately uncompressed so large arrays such as U_s can
later be opened with ``numpy.load(..., mmap_mode="r")``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
from scipy import linalg
from tqdm import tqdm


# Primary experiment parameters.
POD_RANK = 200
ISVD_RANK = 300
SNAPSHOT_BATCH_SIZE = 100
DATA_RANGE = "0:500"  # Python-style snapshot range, e.g. "0:500".

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FILE = SCRIPT_DIR / "data" / "Challenge1.1_train.h5"
RANGE_LABEL = DATA_RANGE.replace(":", "_")
OUTPUT_DIR = SCRIPT_DIR / "results" / f"isvd_{RANGE_LABEL}"
COMPONENTS = ("Uplane", "Vplane", "Wplane")
DTYPE = np.float64  # sparsemodesnet.fit converts input snapshots to float64.
NORMALIZATION = "minmax"


def parse_data_range(value: str, n_snapshots: int) -> slice:
    """Parse a contiguous Python-style range such as ``0:500`` or ``:``."""
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("--data-range must have the form START:STOP")

    try:
        start = int(parts[0]) if parts[0] else None
        stop = int(parts[1]) if parts[1] else None
    except ValueError as error:
        raise ValueError("--data-range bounds must be integers") from error

    start, stop, step = slice(start, stop).indices(n_snapshots)
    if step != 1 or start >= stop:
        raise ValueError("--data-range must select at least one snapshot")
    return slice(start, stop)


def batch_slices(data_range: slice, batch_size: int) -> Iterator[slice]:
    """Yield consecutive slices within a resolved snapshot range."""
    for start in range(data_range.start, data_range.stop, batch_size):
        yield slice(start, min(start + batch_size, data_range.stop))


def inspect_input(h5: h5py.File) -> tuple[int, tuple[int, int], int]:
    """Validate component datasets and return (n, grid_shape, state_dim)."""
    missing = [name for name in COMPONENTS if name not in h5]
    if missing:
        raise KeyError(f"Missing HDF5 datasets: {missing}")

    shape = h5[COMPONENTS[0]].shape
    dtype = h5[COMPONENTS[0]].dtype
    if len(shape) != 3:
        raise ValueError(f"Expected (snapshot, y, x) arrays; got {shape}")

    for name in COMPONENTS[1:]:
        if h5[name].shape != shape:
            raise ValueError(
                f"Component shapes differ: {COMPONENTS[0]}={shape}, "
                f"{name}={h5[name].shape}"
            )
        if h5[name].dtype != dtype:
            raise ValueError(
                f"Component dtypes differ: {COMPONENTS[0]}={dtype}, "
                f"{name}={h5[name].dtype}"
            )

    n_snapshots, ny, nx = shape
    return n_snapshots, (ny, nx), len(COMPONENTS) * ny * nx


def compute_preprocessing_stats(
    h5: h5py.File,
    data_range: slice,
    grid_shape: tuple[int, int],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the mean, shift, and scale used by SparseModesNet.

    SparseModesNet first centers every physical degree of freedom and then
    applies per-feature min-max normalization.  Hence

        shift = min(X - mean(X)) = min(X) - mean(X)
        scale = max(X) - min(X).
    """
    points_per_component = int(np.prod(grid_shape))
    state_dim = len(COMPONENTS) * points_per_component
    sums = np.zeros(state_dim, dtype=DTYPE)
    raw_min = np.full(state_dim, np.inf, dtype=DTYPE)
    raw_max = np.full(state_dim, -np.inf, dtype=DTYPE)

    slices = list(batch_slices(data_range, batch_size))
    for slc in tqdm(slices, desc="Pass 1/3: preprocessing statistics"):
        for component_index, name in enumerate(COMPONENTS):
            values = np.asarray(h5[name][slc], dtype=DTYPE).reshape(
                slc.stop - slc.start, points_per_component
            )
            target = slice(
                component_index * points_per_component,
                (component_index + 1) * points_per_component,
            )
            sums[target] += values.sum(axis=0, dtype=DTYPE)
            raw_min[target] = np.minimum(raw_min[target], values.min(axis=0))
            raw_max[target] = np.maximum(raw_max[target], values.max(axis=0))

    mean = sums / (data_range.stop - data_range.start)
    shift = raw_min - mean
    scale = raw_max - raw_min
    scale[scale == 0.0] = 1.0
    return mean, shift, scale


def load_processed_batch(
    h5: h5py.File,
    slc: slice,
    grid_shape: tuple[int, int],
    mean: np.ndarray,
    shift: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Load one normalized snapshot batch as columns with shape (d, b)."""
    points_per_component = int(np.prod(grid_shape))
    batch_count = slc.stop - slc.start
    batch = np.empty((len(COMPONENTS) * points_per_component, batch_count), dtype=DTYPE)

    for component_index, name in enumerate(COMPONENTS):
        target = slice(
            component_index * points_per_component,
            (component_index + 1) * points_per_component,
        )
        values = np.asarray(h5[name][slc], dtype=DTYPE).reshape(
            batch_count, points_per_component
        )
        batch[target] = values.T

    # This deliberately mirrors sparsemodesnet.preprocess instead of using the
    # algebraically equivalent (X - raw_min) / (raw_max - raw_min).
    batch -= mean[:, None]
    batch -= shift[:, None]
    batch /= scale[:, None]
    return batch


def _orthogonality_error(u: np.ndarray) -> float:
    identity = np.eye(u.shape[1], dtype=u.dtype)
    return float(linalg.norm(u.T @ u - identity, ord="fro"))


def _reorthogonalize(
    u: np.ndarray, singular_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Restore orthogonality without changing the represented matrix."""
    q, r = linalg.qr(u, mode="economic", check_finite=False)
    small = r * singular_values[None, :]
    left, corrected_values, _ = linalg.svd(
        small, full_matrices=False, check_finite=False, lapack_driver="gesdd"
    )
    return q @ left, corrected_values


def update_isvd(
    u: np.ndarray | None,
    singular_values: np.ndarray | None,
    batch: np.ndarray,
    retained_rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Append a column batch and truncate the incremental SVD."""
    if u is None:
        q, r = linalg.qr(batch, mode="economic", check_finite=False)
        left, values, _ = linalg.svd(
            r, full_matrices=False, check_finite=False, lapack_driver="gesdd"
        )
        keep = min(retained_rank, values.size)
        return q @ left[:, :keep], values[:keep]

    assert singular_values is not None
    projection = u.T @ batch
    residual = batch - u @ projection

    # A second projection substantially reduces loss of orthogonality when a
    # new batch is already close to the retained subspace.
    correction = u.T @ residual
    residual -= u @ correction
    projection += correction

    q, r = linalg.qr(residual, mode="economic", check_finite=False)
    old_rank = singular_values.size
    residual_rank = r.shape[0]
    core = np.zeros((old_rank + residual_rank, old_rank + batch.shape[1]), dtype=DTYPE)
    core[:old_rank, :old_rank] = np.diag(singular_values)
    core[:old_rank, old_rank:] = projection
    core[old_rank:, old_rank:] = r

    left, values, _ = linalg.svd(
        core, full_matrices=False, check_finite=False, lapack_driver="gesdd"
    )
    keep = min(retained_rank, values.size)
    left = left[:, :keep]
    updated_u = u @ left[:old_rank] + q @ left[old_rank:]
    updated_values = values[:keep]

    if _orthogonality_error(updated_u) > 1e-8:
        updated_u, updated_values = _reorthogonalize(updated_u, updated_values)
    return updated_u, updated_values


def compute_isvd(
    h5: h5py.File,
    data_range: slice,
    grid_shape: tuple[int, int],
    batch_size: int,
    retained_rank: int,
    mean: np.ndarray,
    shift: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the retained incremental basis."""
    u: np.ndarray | None = None
    singular_values: np.ndarray | None = None
    slices = list(batch_slices(data_range, batch_size))

    for slc in tqdm(slices, desc="Pass 2/3: incremental SVD"):
        batch = load_processed_batch(h5, slc, grid_shape, mean, shift, scale)
        u, singular_values = update_isvd(u, singular_values, batch, retained_rank)

    assert u is not None and singular_values is not None
    return u, singular_values


def compute_coordinates(
    h5: h5py.File,
    output_path: Path,
    u: np.ndarray,
    data_range: slice,
    grid_shape: tuple[int, int],
    batch_size: int,
    mean: np.ndarray,
    shift: np.ndarray,
    scale: np.ndarray,
) -> tuple[float, float]:
    """Save Z = U.T X and return captured energy and relative residual."""
    n_snapshots = data_range.stop - data_range.start
    coordinates = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=DTYPE,
        shape=(u.shape[1], n_snapshots),
    )
    total_energy = 0.0
    projected_energy = 0.0
    slices = list(batch_slices(data_range, batch_size))

    for slc in tqdm(slices, desc="Pass 3/3: POD coordinates"):
        batch = load_processed_batch(h5, slc, grid_shape, mean, shift, scale)
        z_batch = u.T @ batch
        output_slice = slice(slc.start - data_range.start, slc.stop - data_range.start)
        coordinates[:, output_slice] = z_batch
        total_energy += float(np.sum(batch * batch, dtype=DTYPE))
        projected_energy += float(np.sum(z_batch * z_batch, dtype=DTYPE))

    coordinates.flush()
    del coordinates
    captured_fraction = projected_energy / total_energy
    relative_residual = np.sqrt(
        max(total_energy - projected_energy, 0.0) / total_energy
    )
    return captured_fraction, float(relative_residual)


def estimate_working_memory_gib(
    state_dim: int, isvd_rank: int, batch_size: int
) -> float:
    """Return a conservative estimate for dominant dense work arrays."""
    elements = state_dim * (4 * isvd_rank + 4 * batch_size)
    return elements * np.dtype(DTYPE).itemsize / 2**30


def main() -> None:
    if POD_RANK < 1:
        raise ValueError("POD_RANK must be positive")
    if ISVD_RANK < POD_RANK:
        raise ValueError("ISVD_RANK must be at least POD_RANK")
    if SNAPSHOT_BATCH_SIZE < 1:
        raise ValueError("SNAPSHOT_BATCH_SIZE must be positive")

    started = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(INPUT_FILE, "r") as h5:
        source_snapshot_count, grid_shape, state_dim = inspect_input(h5)
        data_range = parse_data_range(DATA_RANGE, source_snapshot_count)
        n_snapshots = data_range.stop - data_range.start
        if POD_RANK > n_snapshots:
            raise ValueError("POD_RANK cannot exceed the snapshot count")
        if ISVD_RANK > n_snapshots:
            raise ValueError("ISVD_RANK cannot exceed the snapshot count")

        print(f"Input: {INPUT_FILE}")
        print(f"Source snapshots: {source_snapshot_count:,}")
        print(
            f"Selected snapshots: {data_range.start}:{data_range.stop} "
            f"({n_snapshots:,} total)"
        )
        print(f"Grid: {grid_shape[0]} x {grid_shape[1]}")
        print(f"State dimension: {state_dim:,}")
        print(
            "Estimated dense working memory: "
            f"{estimate_working_memory_gib(state_dim, ISVD_RANK, SNAPSHOT_BATCH_SIZE):.1f} GiB"
        )

        mean, shift, scale = compute_preprocessing_stats(
            h5, data_range, grid_shape, SNAPSHOT_BATCH_SIZE
        )
        retained_u, retained_values = compute_isvd(
            h5,
            data_range,
            grid_shape,
            SNAPSHOT_BATCH_SIZE,
            ISVD_RANK,
            mean,
            shift,
            scale,
        )

        # Copy the final candidate basis so the larger intermediate basis can
        # be released before the coordinate pass.
        u = np.ascontiguousarray(retained_u[:, :POD_RANK])
        singular_values = retained_values[:POD_RANK].copy()
        del retained_u, retained_values
        orthogonality_error = _orthogonality_error(u)

        np.save(OUTPUT_DIR / "U.npy", u)
        np.save(OUTPUT_DIR / "singular_values.npy", singular_values)
        np.save(OUTPUT_DIR / "mean.npy", mean)
        np.save(OUTPUT_DIR / "shift.npy", shift)
        np.save(OUTPUT_DIR / "scale.npy", scale)

        captured_fraction, relative_residual = compute_coordinates(
            h5,
            OUTPUT_DIR / "Z.npy",
            u,
            data_range,
            grid_shape,
            SNAPSHOT_BATCH_SIZE,
            mean,
            shift,
            scale,
        )

    elapsed_seconds = time.perf_counter() - started
    metadata = {
        "algorithm": "batch_incremental_svd",
        "source_file": str(INPUT_FILE.resolve()),
        "component_order": list(COMPONENTS),
        "snapshot_layout": ["snapshot", "y", "x"],
        "flattening_order": "component-blocked, NumPy C order within each component",
        "source_snapshot_count": source_snapshot_count,
        "snapshot_count": n_snapshots,
        "data_range": {
            "start": data_range.start,
            "stop": data_range.stop,
        },
        "grid_shape_yx": list(grid_shape),
        "state_dimension": state_dim,
        "pod_rank": POD_RANK,
        "isvd_rank": ISVD_RANK,
        "snapshot_batch_size": SNAPSHOT_BATCH_SIZE,
        "dtype": np.dtype(DTYPE).name,
        "preprocessing": {
            "center": True,
            "normalize_data": True,
            "normalize_type": NORMALIZATION,
            "zero_scale_replacement": 1.0,
        },
        "artifacts": {
            "U": "U.npy",
            "Z": "Z.npy",
            "singular_values": "singular_values.npy",
            "mean": "mean.npy",
            "shift": "shift.npy",
            "scale": "scale.npy",
        },
        "diagnostics": {
            "orthogonality_error_fro": orthogonality_error,
            "captured_energy_fraction": captured_fraction,
            "relative_projection_residual": relative_residual,
            "elapsed_seconds": elapsed_seconds,
        },
    }
    with (OUTPUT_DIR / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    print(f"Saved artifacts to: {OUTPUT_DIR}")
    print(f"U shape: {u.shape}; Z shape: ({u.shape[1]}, {n_snapshots})")
    print(f"Orthogonality error: {orthogonality_error:.3e}")
    print(f"Captured energy: {captured_fraction:.6%}")
    print(f"Relative projection residual: {relative_residual:.6e}")
    print(f"Elapsed time: {elapsed_seconds / 60:.2f} minutes")


if __name__ == "__main__":
    main()
