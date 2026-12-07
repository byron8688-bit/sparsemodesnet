import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sparsemodesnet.config import SparseModesNetConfig
from sparsemodesnet.dataset import H5PODBatchDataset


@dataclass(frozen=True)
class PODArtifacts:
    directory: Path
    snapshot_file: Path
    u_path: Path
    z_path: Path
    mean_path: Path
    shift_path: Path
    scale_path: Path
    state_dimension: int
    snapshot_count: int
    data_start: int
    data_stop: int
    component_order: tuple[str, ...]
    grid_shape: tuple[int, int]
    pod_rank: int

    @classmethod
    def load(
        cls, directory: str | Path, config: SparseModesNetConfig
    ) -> "PODArtifacts":
        """Load and validate a streaming-POD artifact set."""
        directory = Path(directory)
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing POD metadata: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        artifact_names = metadata.get("artifacts", {})

        def artifact_path(name: str) -> Path:
            filename = artifact_names.get(name)
            if not filename:
                raise ValueError(f"metadata.json does not define artifact {name!r}")
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing POD artifact: {path}")
            return path

        snapshot_count = int(metadata["snapshot_count"])
        data_start = int(metadata["data_range"]["start"])
        data_stop = int(metadata["data_range"]["stop"])
        if data_stop - data_start != snapshot_count:
            raise ValueError("Artifact data range does not match snapshot_count")

        pod_rank = int(metadata["pod_rank"])
        if config.s > pod_rank:
            raise ValueError(
                f"config.s={config.s} exceeds artifact POD rank {pod_rank}"
            )
        if config.r > config.s:
            raise ValueError("config.r cannot exceed config.s")
        if config.preprocessing.whiten:
            raise ValueError("Streaming POD artifacts do not support whitening")

        preprocessing = metadata.get("preprocessing", {})
        expected = {
            "center": config.preprocessing.center,
            "normalize_data": config.preprocessing.normalize_data,
            "normalize_type": config.preprocessing.normalize_type,
        }
        for key, expected_value in expected.items():
            actual = preprocessing.get(key)
            if actual != expected_value:
                raise ValueError(
                    f"Artifact preprocessing {key}={actual!r} does not match "
                    f"config value {expected_value!r}"
                )

        snapshot_file = config.data.snapshot_file or metadata.get("source_file")
        if not snapshot_file:
            raise ValueError("No snapshot file is defined in the config or metadata")

        return cls(
            directory=directory,
            snapshot_file=Path(snapshot_file),
            u_path=artifact_path("U"),
            z_path=artifact_path("Z"),
            mean_path=artifact_path("mean"),
            shift_path=artifact_path("shift"),
            scale_path=artifact_path("scale"),
            state_dimension=int(metadata["state_dimension"]),
            snapshot_count=snapshot_count,
            data_start=data_start,
            data_stop=data_stop,
            component_order=tuple(metadata["component_order"]),
            grid_shape=tuple(metadata["grid_shape_yx"]),
            pod_rank=pod_rank,
        )

    def dataset(
        self,
        batch_size: int,
        *,
        pod_rank: int | None = None,
        pod_indices: np.ndarray | None = None,
    ) -> H5PODBatchDataset:
        return H5PODBatchDataset(
            snapshot_file=self.snapshot_file,
            z_path=self.z_path,
            mean_path=self.mean_path,
            shift_path=self.shift_path,
            scale_path=self.scale_path,
            data_start=self.data_start,
            data_stop=self.data_stop,
            component_order=self.component_order,
            grid_shape=self.grid_shape,
            state_dimension=self.state_dimension,
            pod_rank=pod_rank,
            pod_indices=pod_indices,
            batch_size=batch_size,
            dtype=np.float64,
        )

    def load_basis(self, indices: np.ndarray) -> np.ndarray:
        basis = np.load(self.u_path, mmap_mode="r")
        if basis.ndim != 2 or basis.shape[0] != self.state_dimension:
            raise ValueError(
                f"U must have shape ({self.state_dimension}, s); got {basis.shape}"
            )
        if indices.size == 0 or indices.min() < 0 or indices.max() >= basis.shape[1]:
            raise ValueError("Selected mode indices are outside the stored POD basis")
        return np.array(basis[:, indices], dtype=np.float64, order="C", copy=True)
