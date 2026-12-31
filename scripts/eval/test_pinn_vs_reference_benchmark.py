#!/usr/bin/env python3
"""
Deterministic unit tests for Week 4 Day 23 benchmark evaluator & export schema.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.run_pinn_vs_reference_benchmark import (  # noqa: E402
    BENCHMARK_PROVENANCE_TAG,
    CSV_COLUMNS,
    evaluate_checkpoint,
    load_frozen_validation,
    set_deterministic_seed,
    write_outputs,
)


class BenchmarkEvaluatorTests(unittest.TestCase):
    """Verify hash lock, determinism, separated metrics, and schema compliance."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.frozen_npz = REPO_ROOT / "data/benchmarks/frozen_validation_sets.npz"
        cls.frozen_json = REPO_ROOT / "data/benchmarks/frozen_validation_split.json"
        cls.ckpt_path = REPO_ROOT / "pinn/models/aerotwin_physical_benchmark.pth"
        cls.sensor_npz = REPO_ROOT / "data/sensors/sensors_noise_0p5k.npz"
        cls.schema_json = REPO_ROOT / "docs/benchmarks/benchmark_export_schema.json"

    def test_frozen_hash_verification_rejects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "bad_split.json"
            payload = json.loads(self.frozen_json.read_text(encoding="utf-8"))
            payload["locked_npz_sha256"] = "0" * 64
            bad_json.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_frozen_validation(self.frozen_npz, bad_json, verify_hash=True)

    def test_deterministic_accuracy_and_schema_compliance(self) -> None:
        arrays, split_cfg = load_frozen_validation(self.frozen_npz, self.frozen_json, verify_hash=True)
        schema = json.loads(self.schema_json.read_text(encoding="utf-8"))

        set_deterministic_seed(20261226)
        rep1, csv1 = evaluate_checkpoint(
            model_id="week2_forward_100ep",
            label="PINN (week2_forward_100ep)",
            checkpoint_path=self.ckpt_path,
            arrays=arrays,
            device="cpu",
            sensor_npz=self.sensor_npz,
            batch_sizes=(1, 2360),
            warmup=1,
            repeats=3,
            seed=20261226,
        )

        set_deterministic_seed(20261226)
        rep2, _ = evaluate_checkpoint(
            model_id="week2_forward_100ep",
            label="PINN (week2_forward_100ep)",
            checkpoint_path=self.ckpt_path,
            arrays=arrays,
            device="cpu",
            sensor_npz=self.sensor_npz,
            batch_sizes=(1, 2360),
            warmup=1,
            repeats=3,
            seed=20261226,
        )

        # Deterministic equality across all accuracy metrics and probe predictions
        for key in schema["model_entry_schema"]["accuracy_metrics_fields"]:
            self.assertIn(key, rep1["accuracy_metrics"])
            if key == "bc_regions":
                self.assertEqual(rep1["accuracy_metrics"][key], rep2["accuracy_metrics"][key])
            else:
                v1, v2 = rep1["accuracy_metrics"][key], rep2["accuracy_metrics"][key]
                self.assertIsNotNone(v1)
                self.assertAlmostEqual(float(v1), float(v2), places=12)
                self.assertTrue(np.isfinite(float(v1)))

        # Validate frontend ComparisonChart dataset compatibility
        fc = rep1["frontend_comparison_datasets"]
        self.assertIn("1_blade_interior_centroid", fc)
        ds = fc["1_blade_interior_centroid"]
        self.assertEqual(ds["pinnUnit"], "K")
        self.assertEqual(ds["referenceUnit"], "K")
        self.assertEqual(ds["provenanceTag"], BENCHMARK_PROVENANCE_TAG)
        self.assertEqual(len(ds["pinnSeries"]), 11)
        self.assertEqual(len(ds["referenceSeries"]), 11)
        for p_pt, r_pt in zip(ds["pinnSeries"], ds["referenceSeries"]):
            self.assertAlmostEqual(p_pt["t"], r_pt["t"], places=6)
            self.assertTrue(200.0 <= p_pt["y"] <= 2000.0)

        # Validate JSON & CSV serialization round-trip
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "metrics.json"
            out_csv = Path(tmp) / "metrics.csv"
            payload = {
                "schema_version": "1.0",
                "benchmark_label": BENCHMARK_PROVENANCE_TAG,
                "benchmark_label_notice": (
                    "Exact analytical solution to the 3D transient heat equation over the bounding box "
                    "(not full Navier-Stokes CFD or experimental rig telemetry)."
                ),
                "validation_npz_sha256": split_cfg["verified_sha256"],
                "frozen_seed": int(split_cfg["frozen_seed"]),
                "generated_at_utc": "2026-12-28T00:00:00+00:00",
                "models": [rep1],
            }
            write_outputs(payload, csv1, out_json, out_csv)
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            for req in schema["required_top_level_fields"]:
                self.assertIn(req, loaded)

            lines = out_csv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], f"# benchmark_label={BENCHMARK_PROVENANCE_TAG}")
            rows = list(csv.DictReader(lines[1:]))
            self.assertEqual(list(rows[0].keys()), CSV_COLUMNS)
            self.assertEqual(len(rows), 11)

    def test_missing_sensor_fallback_preserves_k_true_and_disk_load_positive(self) -> None:
        arrays, _ = load_frozen_validation(self.frozen_npz, self.frozen_json, verify_hash=True)
        rep, _ = evaluate_checkpoint(
            model_id="no_sensor_check",
            label="PINN (no_sensor_check)",
            checkpoint_path=self.ckpt_path,
            arrays=arrays,
            device="cpu",
            sensor_npz=None,
            batch_sizes=(1,),
            warmup=1,
            repeats=2,
            seed=20261226,
        )
        self.assertIsNone(rep["accuracy_metrics"]["sensor_mse_k2"])
        self.assertAlmostEqual(float(rep["inverse_metrics"]["k_true_w_mk"]), 11.4, places=6)
        self.assertGreater(float(rep["performance_metrics"]["model_load_ms_once"]), 0.0)


if __name__ == "__main__":
    unittest.main()
