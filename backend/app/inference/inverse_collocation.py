"""Validated access to AeroTwin's committed blade collocation bundle."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from collections.abc import Sequence


class CollocationBundleError(RuntimeError):
    """The configured geometry-validated collocation bundle is unavailable."""


class NpzInteriorCollocationSampler:
    """Sample physical PDE points from the validated mesh-derived X_int array."""

    def __init__(self, bundle_path: str | Path, *, count: int = 1024, seed: int = 42):
        import numpy as np

        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Collocation count must be a positive integer.")
        self.count = count
        self.seed = seed
        path = Path(bundle_path).resolve()
        self.bundle_path = str(path)
        if not path.is_file():
            raise CollocationBundleError(f"Collocation bundle not found: {path}")

        try:
            with np.load(path, allow_pickle=False) as bundle:
                required = {"X_int", "bbox_min", "bbox_max", "time_bounds", "metadata_json"}
                missing = required.difference(bundle.files)
                if missing:
                    raise ValueError(f"Missing arrays: {sorted(missing)}")
                points = np.asarray(bundle["X_int"], dtype=np.float32)
                bbox_min = np.asarray(bundle["bbox_min"], dtype=np.float64)
                bbox_max = np.asarray(bundle["bbox_max"], dtype=np.float64)
                time_bounds = np.asarray(bundle["time_bounds"], dtype=np.float64)
                metadata = json.loads(str(bundle["metadata_json"].item()))
                if not isinstance(metadata, dict):
                    raise ValueError("metadata_json must decode to a JSON object.")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise CollocationBundleError(f"Invalid collocation bundle: {exc}") from exc

        if points.ndim != 2 or points.shape[1] != 4 or len(points) == 0:
            raise ValueError("X_int must have shape (N, 4) and contain points.")
        if not np.isfinite(points).all():
            raise ValueError("X_int contains NaN or Infinity.")
        expected_min = np.array([-0.067045, -0.000997, 0.0])
        expected_max = np.array([0.001, 0.038, 0.02])
        if bbox_min.shape != (3,) or bbox_max.shape != (3,):
            raise ValueError("Invalid collocation spatial bounds.")
        if not np.allclose(bbox_min, expected_min, atol=1e-6):
            raise ValueError("Collocation minimum bounds do not match the turbine blade.")
        if not np.allclose(bbox_max, expected_max, atol=1e-6):
            raise ValueError("Collocation maximum bounds do not match the turbine blade.")
        if time_bounds.shape != (2,) or not np.allclose(time_bounds, [0.0, 10.0]):
            raise ValueError("Collocation time bounds must be [0, 10] seconds.")
        if metadata.get("schema_version") != "1.0":
            raise ValueError("Unsupported collocation schema version.")
        if metadata.get("mesh_asset") != "data/meshes/turbine_blade.stl":
            raise ValueError("Collocation bundle references an unexpected mesh asset.")
        if metadata.get("mesh_sha256") != "B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459":
            raise ValueError("Collocation bundle mesh checksum is not the approved turbine blade.")
        if metadata.get("valid_triangles_used") != 4716:
            raise ValueError("Collocation metadata does not match the inspected blade mesh.")
        if (
            np.any(points[:, :3] < bbox_min - 1e-6)
            or np.any(points[:, :3] > bbox_max + 1e-6)
            or np.any(points[:, 3] <= 0.0)
            or np.any(points[:, 3] > 10.0)
        ):
            raise ValueError("X_int contains coordinates outside the approved space-time bounds.")
        self._points = points.copy()

    def __call__(
        self, observations: Sequence[dict[str, Any]], *, device: str
    ) -> list[list[float]]:
        del observations, device
        import numpy as np

        count = min(self.count, len(self._points))
        indices = np.random.default_rng(self.seed).choice(
            len(self._points), size=count, replace=False
        )
        return self._points[indices].tolist()
