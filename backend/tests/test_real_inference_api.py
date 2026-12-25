
import unittest
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi
from backend.app.inference.physical_benchmark_adapter import (
    PhysicalBenchmarkAdapter,
)


CHECKPOINT = Path("pinn/models/aerotwin_physical_benchmark.pth")


class RealInferenceAPITests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not CHECKPOINT.is_file():
            raise unittest.SkipTest(
                f"Real checkpoint is not present in this checkout: {CHECKPOINT}"
            )

        cls.adapter = PhysicalBenchmarkAdapter(
            checkpoint_path=CHECKPOINT,
            device="cpu",
        )
        cls.adapter.load()

        cls.settings = Settings(
            model_path=str(CHECKPOINT),
            allow_mock_fallback=False,
            model_device="cpu",
        )
        cls.app = create_app(settings=cls.settings)

    def test_single_prediction_matches_direct_model(self):
        point = {
            "x": -0.03,
            "y": 0.015,
            "z": 0.01,
            "t": 2.5,
        }

        direct = self.adapter.predict([
            [point["x"], point["y"], point["z"], point["t"]]
        ])

        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={
                **point,
                "options": {"allow_mock": False},
            },
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        self.assertFalse(result["is_mock"])
        self.assertEqual(result["model"]["mode"], "real")

        actual = result["predictions"][0]["temperature_k"]
        self.assertAlmostEqual(actual, direct[0], places=4)

    def test_batch_predictions_match_direct_model(self):
        points = [
            [-0.03, 0.015, 0.01, 2.5],
            [-0.02, 0.020, 0.01, 5.0],
            [-0.01, 0.025, 0.015, 7.5],
        ]

        direct = self.adapter.predict(points)

        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={
                "coordinates": [
                    dict(zip(("x", "y", "z", "t"), point))
                    for point in points
                ],
                "options": {"allow_mock": False},
            },
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        self.assertFalse(result["is_mock"])
        self.assertEqual(result["count"], len(points))

        predictions = result["predictions"]

        for index, prediction in enumerate(predictions):
            for key, value in zip(("x", "y", "z", "t"), points[index]):
                self.assertAlmostEqual(prediction[key], value)

            self.assertAlmostEqual(
                prediction["temperature_k"],
                direct[index],
                places=4,
            )

    def test_selected_time_batch_supports_window_boundaries_and_preserves_order(self):
        points = [
            [-0.03, 0.015, 0.01, 10.0],
            [-0.02, 0.020, 0.01, 0.0],
            [-0.01, 0.025, 0.015, 5.0],
        ]
        direct = self.adapter.predict(points)

        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={
                "coordinates": [
                    dict(zip(("x", "y", "z", "t"), point))
                    for point in points
                ],
                "options": {"allow_mock": False},
            },
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertFalse(result["is_mock"])
        self.assertEqual(result["count"], len(points))

        for index, prediction in enumerate(result["predictions"]):
            self.assertEqual(prediction["t"], points[index][3])
            self.assertAlmostEqual(
                prediction["temperature_k"], direct[index], places=4
            )

    def test_api_reports_real_checkpoint(self):
        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={
                "x": -0.03,
                "y": 0.015,
                "z": 0.01,
                "t": 2.5,
                "options": {"allow_mock": False},
            },
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()

        self.assertEqual(
            result["model"]["checkpoint"],
            CHECKPOINT.name,
        )
        self.assertEqual(result["model"]["mode"], "real")


if __name__ == "__main__":
    unittest.main()
