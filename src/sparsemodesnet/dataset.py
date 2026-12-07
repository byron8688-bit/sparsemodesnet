import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PODReconDataset(Dataset):
    """
    Given:
      - Z_np ∈ R^{s x n} (POD coefficients = V_s^T X)
      - X_np ∈ R^{d x n} (original snapshots)
    Creates n samples; each sample i returns (z_i, x_i).
    """

    def __init__(self, Z_np: np.ndarray, X_np: np.ndarray, type: str = "float32"):
        assert Z_np.ndim == 2 and X_np.ndim == 2
        s, n1 = Z_np.shape
        d, n2 = X_np.shape
        assert n1 == n2, "Mismatch in number of snapshots."
        # store row‐major so Dataset returns (z_i, x_i)
        self.Z = Z_np.T.copy().astype(
            np.float32 if type == "float32" else np.float64
        )  # (n, s)
        self.X = X_np.T.copy().astype(
            np.float32 if type == "float32" else np.float64
        )  # (n, d)

    def __len__(self):
        return self.Z.shape[0]

    def __getitem__(self, idx):
        return self.Z[idx, :], self.X[idx, :]


class H5PODBatchDataset(Dataset):
    """Yield preprocessed HDF5 batches with matching POD coordinates."""

    def __init__(
        self,
        snapshot_file: str | Path,
        z_path: str | Path,
        mean_path: str | Path,
        shift_path: str | Path,
        scale_path: str | Path,
        data_start: int,
        data_stop: int,
        component_order: list[str] | tuple[str, ...],
        grid_shape: tuple[int, int],
        state_dimension: int,
        pod_rank: int | None,
        batch_size: int,
        dtype: np.dtype = np.float64,
        pod_indices: np.ndarray | None = None,
    ):
        self.snapshot_file = Path(snapshot_file)
        self.data_start = data_start
        self.data_stop = data_stop
        self.component_order = tuple(component_order)
        self.grid_shape = tuple(grid_shape)
        self.state_dimension = state_dimension
        self.batch_size = batch_size
        self.dtype = np.dtype(dtype)
        self._h5 = None

        if data_start < 0 or data_stop <= data_start:
            raise ValueError("The artifact data range must be non-empty")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.z = np.load(z_path, mmap_mode="r")
        self.mean = np.load(mean_path, mmap_mode="r")
        self.shift = np.load(shift_path, mmap_mode="r")
        self.scale = np.load(scale_path, mmap_mode="r")

        if (pod_rank is None) == (pod_indices is None):
            raise ValueError("Provide exactly one of pod_rank or pod_indices")
        if pod_indices is None:
            if pod_rank is None or pod_rank < 1:
                raise ValueError("pod_rank must be positive")
            pod_indices = np.arange(pod_rank, dtype=np.int64)
        self.pod_indices = np.asarray(pod_indices, dtype=np.int64)
        if self.pod_indices.ndim != 1 or self.pod_indices.size == 0:
            raise ValueError("pod_indices must be a non-empty one-dimensional array")

        snapshot_count = data_stop - data_start
        if self.z.ndim != 2:
            raise ValueError(f"Z must be two-dimensional; got {self.z.shape}")
        if self.pod_indices.min() < 0 or self.pod_indices.max() >= self.z.shape[0]:
            raise ValueError("pod_indices are outside the stored Z rows")
        if self.z.shape[1] != snapshot_count:
            raise ValueError(
                "Z snapshot count does not match the artifact data range: "
                f"{self.z.shape[1]} != {snapshot_count}"
            )
        for name, values in (
            ("mean", self.mean),
            ("shift", self.shift),
            ("scale", self.scale),
        ):
            if values.shape != (state_dimension,):
                raise ValueError(
                    f"{name} must have shape ({state_dimension},); "
                    f"got {values.shape}"
                )

        points_per_component = int(np.prod(self.grid_shape))
        expected_dimension = len(self.component_order) * points_per_component
        if expected_dimension != state_dimension:
            raise ValueError(
                "Component order and grid shape imply state dimension "
                f"{expected_dimension}, not {state_dimension}"
            )

        with h5py.File(self.snapshot_file, "r") as h5:
            for component in self.component_order:
                if component not in h5:
                    raise KeyError(f"Snapshot file is missing component {component!r}")
                if h5[component].shape[0] < data_stop:
                    raise ValueError(
                        f"Component {component!r} has only "
                        f"{h5[component].shape[0]} snapshots"
                    )
                if tuple(h5[component].shape[1:]) != self.grid_shape:
                    raise ValueError(
                        f"Component {component!r} has grid shape "
                        f"{h5[component].shape[1:]}, expected {self.grid_shape}"
                    )

    def __len__(self):
        snapshot_count = self.data_stop - self.data_start
        return math.ceil(snapshot_count / self.batch_size)

    def _file(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.snapshot_file, "r")
        return self._h5

    def __getitem__(self, batch_index):
        if isinstance(batch_index, torch.Tensor):
            batch_index = batch_index.item()
        if batch_index < 0 or batch_index >= len(self):
            raise IndexError(batch_index)

        local_start = batch_index * self.batch_size
        local_stop = min(
            local_start + self.batch_size,
            self.data_stop - self.data_start,
        )
        raw_start = self.data_start + local_start
        raw_stop = self.data_start + local_stop
        batch_count = local_stop - local_start
        points_per_component = int(np.prod(self.grid_shape))

        x_batch = np.empty((batch_count, self.state_dimension), dtype=self.dtype)
        h5 = self._file()
        for component_index, component in enumerate(self.component_order):
            target = slice(
                component_index * points_per_component,
                (component_index + 1) * points_per_component,
            )
            values = np.asarray(
                h5[component][raw_start:raw_stop], dtype=self.dtype
            ).reshape(batch_count, points_per_component)
            x_batch[:, target] = values

        x_batch -= self.mean[None, :]
        x_batch -= self.shift[None, :]
        x_batch /= self.scale[None, :]

        z_batch = np.array(
            self.z[self.pod_indices, local_start:local_stop].T,
            dtype=self.dtype,
            order="C",
            copy=True,
        )
        return torch.from_numpy(z_batch), torch.from_numpy(x_batch)

    def close(self):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self):
        self.close()
