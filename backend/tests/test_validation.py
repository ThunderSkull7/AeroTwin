
"""Tests for coordinate validation and prediction API behavior."""

from __future__ import annotations

import unittest

from backend.app.api.validation import (
    MAX_BATCH_SIZE,
    PayloadValidationError,
    validate_prediction_payload,
)
from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


class ValidationUnitTests(unittest.TestCase):
    def test_valid_single_point_preserves_coordinate_order(self) -> None:
        result = validate_prediction_payload(
            {"x": -0.03, "y": 0.015, "z": 0.01, "t": 2.5}
        )
        self.assertEqual(result.mode, "single")
        self.assertEqual(result.coordinates, ((-0.03, 0.015, 0.01, 2.5),))
        self.assertTrue(result.allow_mock)
        self.assertTrue(result.enforce_domain_bounds)

    def test_valid_batch_preserves_order(self) -> None:
        result = validate_prediction_payload(
            {
                "coordinates": [
                    {"x": -0.067045, "y": 0.0, "z": 0.0, "t": 0.0},
                    {"x": 0.001, "y": 0.038, "z": 0.02, "t": 10.0},
                ],
                "options": {"allow_mock": False, "enforce_domain_bounds": True},
            }
        )
        self.assertEqual(result.mode, "batch")
        self.assertEqual(
            result.coordinates,
            (
                (-0.067045, 0.0, 0.0, 0.0),
                (0.001, 0.038, 0.02, 10.0),
            ),
        )
        self.assertFalse(result.allow_mock)

    def test_rejects_integer_too_large_to_convert_to_float(self) -> None:
        with self.assertRaises(PayloadValidationError):
            validate_prediction_payload(
                {"x": 10**10000, "y": 0.01, "z": 0.01, "t": 1.0}
            )

    def test_rejects_boolean_and_non_finite_values(self) -> None:
        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "1.0"):
            with self.subTest(bad=bad):
                with self.assertRaises(PayloadValidationError) as ctx:
                    validate_prediction_payload(
                        {"x": bad, "y": 0.01, "z": 0.01, "t": 1.0}
                    )
                self.assertEqual(ctx.exception.status_code, 422)

    def test_enforces_time_window_zero_to_ten_seconds(self) -> None:
        for bad_t in (-0.001, 10.001):
            with self.subTest(bad_t=bad_t):
                with self.assertRaises(PayloadValidationError) as ctx:
                    validate_prediction_payload(
                        {"x": -0.03, "y": 0.01, "z": 0.01, "t": bad_t}
                    )
                self.assertEqual(
                    ctx.exception.details[0]["reason"], "out_of_time_window"
                )

    def test_rejects_missing_or_both_payload_modes(self) -> None:
        with self.assertRaises(PayloadValidationError):
            validate_prediction_payload({})

        with self.assertRaises(PayloadValidationError):
            validate_prediction_payload(
                {
                    "x": -0.03,
                    "y": 0.01,
                    "z": 0.01,
                    "t": 1.0,
                    "coordinates": [
                        {"x": -0.03, "y": 0.01, "z": 0.01, "t": 1.0}
                    ],
                }
            )

    def test_rejects_empty_and_oversized_batches(self) -> None:
        with self.assertRaises(PayloadValidationError):
            validate_prediction_payload({"coordinates": []})

        oversized = [
            {"x": 0.0, "y": 0.0, "z": 0.0, "t": 0.0}
        ] * (MAX_BATCH_SIZE + 1)

        with self.assertRaises(PayloadValidationError):
            validate_prediction_payload({"coordinates": oversized})

    def test_accepts_batch_at_exact_maximum_size(self) -> None:
        point = {"x": -0.03, "y": 0.01, "z": 0.01, "t": 1.0}
        result = validate_prediction_payload(
            {"coordinates": [point] * MAX_BATCH_SIZE}
        )
        self.assertEqual(len(result.coordinates), MAX_BATCH_SIZE)

    def test_domain_bounds_can_be_opted_out_while_keeping_time_window(self) -> None:
        result = validate_prediction_payload(
            {
                "x": 0.5,
                "y": 0.5,
                "z": 0.5,
                "t": 5.0,
                "options": {"enforce_domain_bounds": False},
            }
        )
        self.assertEqual(result.coordinates, ((0.5, 0.5, 0.5, 5.0),))

    def test_rejects_unsupported_extra_keys(self) -> None:
        with self.assertRaises(PayloadValidationError) as ctx:
            validate_prediction_payload(
                {"x": -0.03, "y": 0.01, "z": 0.01, "t": 1.0, "extra": 123}
            )
        self.assertEqual(ctx.exception.details[0]["reason"], "unexpected_field")

        with self.assertRaises(PayloadValidationError) as ctx:
            validate_prediction_payload(
                {
                    "coordinates": [
                        {
                            "x": -0.03,
                            "y": 0.01,
                            "z": 0.01,
                            "t": 1.0,
                            "foo": 1,
                        }
                    ]
                }
            )
        self.assertEqual(ctx.exception.details[0]["field"], "coordinates[0].foo")

        with self.assertRaises(PayloadValidationError) as ctx:
            validate_prediction_payload(
                {
                    "x": -0.03,
                    "y": 0.01,
                    "z": 0.01,
                    "t": 1.0,
                    "options": {"unknown_opt": True},
                }
            )
        self.assertEqual(ctx.exception.details[0]["field"], "options.unknown_opt")


class PredictValidationRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app(settings=Settings())

    def test_post_predict_returns_single_temperature_prediction(self) -> None:
        resp = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={"x": -0.03, "y": 0.015, "z": 0.01, "t": 2.5},
        )

        self.assertEqual(resp.status_code, 200)

        payload = resp.json()
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["mode"], "single")
        self.assertEqual(payload["count"], 1)
        self.assertTrue(payload["is_mock"])

        prediction = payload["predictions"][0]
        self.assertEqual(prediction["x"], -0.03)
        self.assertEqual(prediction["y"], 0.015)
        self.assertEqual(prediction["z"], 0.01)
        self.assertEqual(prediction["t"], 2.5)
        self.assertIsInstance(prediction["temperature_k"], (int, float))
        self.assertGreaterEqual(prediction["temperature_k"], 200.0)
        self.assertLessEqual(prediction["temperature_k"], 2000.0)

        self.assertEqual(payload["model"]["mode"], "mock")
        self.assertEqual(payload["model"]["device"], "cpu")

    def test_post_predict_returns_batch_temperature_predictions(self) -> None:
        resp = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={
                "coordinates": [
                    {"x": -0.03, "y": 0.015, "z": 0.01, "t": 2.5},
                    {"x": -0.02, "y": 0.02, "z": 0.01, "t": 5.0},
                ]
            },
        )

        self.assertEqual(resp.status_code, 200)

        payload = resp.json()
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["mode"], "batch")
        self.assertEqual(payload["count"], 2)
        self.assertEqual(len(payload["predictions"]), 2)
        self.assertTrue(payload["is_mock"])

        for prediction in payload["predictions"]:
            self.assertIn("temperature_k", prediction)
            self.assertGreaterEqual(prediction["temperature_k"], 200.0)
            self.assertLessEqual(prediction["temperature_k"], 2000.0)

    def test_post_predict_rejects_invalid_utf8_with_400(self) -> None:
        response = request_asgi(
            self.app, "POST", "/api/v1/predict", raw_body=b"\xff\xfe"
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "BAD_REQUEST")

    def test_post_predict_rejects_deeply_nested_json_with_400(self) -> None:
        nested_json = b"[" * 1100 + b"]" * 1100
        response = request_asgi(
            self.app, "POST", "/api/v1/predict", raw_body=nested_json
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "BAD_REQUEST")

    def test_post_predict_rejects_non_object_json_with_400(self) -> None:
        resp = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body=[1, 2, 3],
        )

        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error"]["code"], "BAD_REQUEST")

    def test_post_predict_rejects_invalid_time_with_422(self) -> None:
        resp = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={"x": -0.03, "y": 0.015, "z": 0.01, "t": 12.0},
        )

        self.assertEqual(resp.status_code, 422)
        payload = resp.json()
        self.assertEqual(payload["error"]["code"], "VALIDATION_ERROR")
        self.assertEqual(payload["error"]["details"][0]["field"], "t")

    def test_post_predict_rejects_invalid_domain_coordinate_with_422(self) -> None:
        resp = request_asgi(
            self.app,
            "POST",
            "/api/v1/predict",
            json_body={"x": 5.0, "y": 0.015, "z": 0.01, "t": 2.5},
        )

        self.assertEqual(resp.status_code, 422)
        payload = resp.json()
        self.assertEqual(payload["error"]["code"], "VALIDATION_ERROR")
        self.assertEqual(
            payload["error"]["details"][0]["reason"], "out_of_domain_bounds"
        )

    def test_post_predict_rejects_mock_when_mock_is_disabled(self) -> None:
        resp = request_asgi(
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

        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["error"]["code"], "MODEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
