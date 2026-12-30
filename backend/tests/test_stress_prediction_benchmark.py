"""Unit tests for backend prediction stress-test harness helpers."""

from __future__ import annotations

import unittest

from scripts.perf.stress_prediction_api import (
    compute_latency_summary,
    validate_prediction_batch_integrity,
)


class StressBenchmarkHelperTests(unittest.TestCase):
    def test_compute_latency_summary_percentiles(self) -> None:
        stats = compute_latency_summary([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["min_ms"], 1.0)
        self.assertEqual(stats["p50_ms"], 3.0)
        self.assertEqual(stats["max_ms"], 5.0)
        self.assertGreaterEqual(stats["p95_ms"], stats["p50_ms"])

    def test_validate_prediction_batch_integrity(self) -> None:
        validate_prediction_batch_integrity([800.0, 950.0], 2, is_mock=False)
        with self.assertRaises(RuntimeError):
            validate_prediction_batch_integrity([800.0, 950.0], 2, is_mock=True)
        with self.assertRaises(RuntimeError):
            validate_prediction_batch_integrity([800.0], 2, is_mock=False)
        with self.assertRaises(RuntimeError):
            validate_prediction_batch_integrity([float("nan"), 950.0], 2, is_mock=False)


if __name__ == "__main__":
    unittest.main()
