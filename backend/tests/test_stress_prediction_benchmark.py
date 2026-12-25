from __future__ import annotations

import unittest

from scripts.perf.stress_prediction_api import (
    percentile,
    summarize,
    validate_response,
)


class StressPredictionBenchmarkTests(unittest.TestCase):
    def test_percentile_interpolates_between_samples(self) -> None:
        self.assertEqual(percentile([0.0, 10.0], 0.5), 5.0)

    def test_summarize_reports_latency_distribution(self) -> None:
        result = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(result["min_ms"], 1.0)
        self.assertEqual(result["median_ms"], 3.0)
        self.assertEqual(result["p95_ms"], 4.8)
        self.assertEqual(result["max_ms"], 5.0)

    def test_validate_response_accepts_complete_real_result(self) -> None:
        validate_response({
            "status": "success",
            "count": 2,
            "is_mock": False,
            "predictions": [{}, {}],
        }, 2)

    def test_validate_response_rejects_partial_result(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            validate_response({
                "status": "success",
                "count": 2,
                "is_mock": False,
                "predictions": [{}],
            }, 2)

    def test_validate_response_rejects_mock_result(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "real-model"):
            validate_response({
                "status": "success",
                "count": 1,
                "is_mock": True,
                "predictions": [{}],
            }, 1)


if __name__ == "__main__":
    unittest.main()
