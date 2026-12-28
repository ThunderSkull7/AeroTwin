"""Tests for the geometry-validated collocation bundle sampler."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in minimal environments
    np = None

from backend.app.inference.inverse_collocation import (
    CollocationBundleError,
    NpzInteriorCollocationSampler,
)


@unittest.skipIf(np is None, "NumPy is required for collocation bundle tests")
class NpzInteriorCollocationSamplerTests(unittest.TestCase):
    def _bundle(self, path: Path, points=None):
        if points is None:
            points = np.array([
                [-0.03, 0.015, 0.01, 1.0],
                [-0.02, 0.012, 0.011, 2.0],
                [-0.04, 0.020, 0.009, 3.0],
            ], dtype=np.float32)
        np.savez_compressed(
            path,
            X_int=points,
            bbox_min=np.array([-0.067045, -0.000997, 0.0]),
            bbox_max=np.array([0.001, 0.038, 0.02]),
            time_bounds=np.array([0.0, 10.0]),
            metadata_json=np.array(json.dumps({
                "schema_version": "1.0",
                "valid_triangles_used": 4716,
                "mesh_asset": "data/meshes/turbine_blade.stl",
                "mesh_sha256": "B6196C07D064D0CAAE107F3A10A25EF86EAB5824EC5D18512441941924543459",
            })),
        )

    def test_samples_deterministic_subset_of_validated_physical_points(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "collocation.npz"
            self._bundle(path)
            sampler = NpzInteriorCollocationSampler(path, count=2, seed=17)
            first = sampler([], device="cpu")
            second = sampler([], device="cpu")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(first[0]), 4)
        self.assertTrue(all(0.0 < row[3] <= 10.0 for row in first))

    def test_rejects_missing_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CollocationBundleError):
                NpzInteriorCollocationSampler(Path(directory) / "missing.npz")

    def test_rejects_non_finite_collocation_points(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            points = np.array([[np.nan, 0.01, 0.01, 1.0]], dtype=np.float32)
            self._bundle(path, points)
            with self.assertRaises(ValueError):
                NpzInteriorCollocationSampler(path)

    def test_rejects_wrong_geometry_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-bounds.npz"
            self._bundle(path)
            with np.load(path, allow_pickle=False) as bundle:
                arrays = {key: bundle[key] for key in bundle.files}
            arrays["bbox_max"] = np.array([1.0, 1.0, 1.0])
            np.savez_compressed(path, **arrays)
            with self.assertRaises(ValueError):
                NpzInteriorCollocationSampler(path)


if __name__ == "__main__":
    unittest.main()
