"""Unit tests for inverse request validation."""

from __future__ import annotations

import math
import unittest

from backend.app.api.inverse_validation import (
    InversePayloadValidationError,
    validate_inverse_payload,
)


def valid_payload():
    return {
        "observations": [
            {
                "sensor_id": "sensor_001",
                "x": -0.03,
                "y": 0.015,
                "z": 0.01,
                "t": 2.5,
                "sensor_temperature": 850.0,
            }
        ],
        "config": {"initial_k": 20.0, "epochs": 1000},
    }


class InverseValidationTests(unittest.TestCase):
    def test_accepts_valid_request_and_normalizes_numbers(self):
        result = validate_inverse_payload(valid_payload())
        self.assertEqual(result.initial_k, 20.0)
        self.assertEqual(result.epochs, 1000)
        self.assertEqual(result.observations[0]["sensor_id"], "sensor_001")
        self.assertEqual(result.observations[0]["sensor_temperature"], 850.0)

    def test_rejects_conductivity_endpoints_required_by_sigmoid_parameterization(self):
        for conductivity in (5.0, 40.0):
            payload = valid_payload()
            payload["config"]["initial_k"] = conductivity
            with self.subTest(conductivity=conductivity):
                with self.assertRaises(InversePayloadValidationError):
                    validate_inverse_payload(payload)

        payload = valid_payload()
        observation = payload["observations"][0]
        observation.update(
            x=-0.067045,
            y=-0.000997,
            z=0.0,
            t=0.0,
            sensor_temperature=200.0,
        )
        validate_inverse_payload(payload)

        observation.update(
            x=0.001,
            y=0.038,
            z=0.020,
            t=10.0,
            sensor_temperature=2000.0,
        )
        validate_inverse_payload(payload)

    def test_rejects_non_object_and_unknown_top_level_fields(self):
        for payload in ([], {"observations": [], "config": {}, "density": 1}):
            with self.subTest(payload=payload):
                with self.assertRaises(InversePayloadValidationError):
                    validate_inverse_payload(payload)

    def test_rejects_empty_observations_and_unknown_observation_fields(self):
        payload = valid_payload()
        payload["observations"] = []
        with self.assertRaises(InversePayloadValidationError):
            validate_inverse_payload(payload)

        payload = valid_payload()
        payload["observations"][0]["extra"] = "no"
        with self.assertRaises(InversePayloadValidationError):
            validate_inverse_payload(payload)

    def test_rejects_invalid_sensor_identifier(self):
        payload = valid_payload()
        payload["observations"][0]["sensor_id"] = "sensor_1"
        with self.assertRaises(InversePayloadValidationError):
            validate_inverse_payload(payload)

    def test_rejects_boolean_non_finite_and_out_of_range_measurements(self):
        for value in (True, math.nan, math.inf, -0.1, 2001):
            payload = valid_payload()
            payload["observations"][0]["sensor_temperature"] = value
            with self.subTest(value=value):
                with self.assertRaises(InversePayloadValidationError):
                    validate_inverse_payload(payload)

    def test_rejects_integer_too_large_to_convert_to_float(self):
        payload = valid_payload()
        payload["observations"][0]["sensor_temperature"] = 10**10000
        with self.assertRaises(InversePayloadValidationError):
            validate_inverse_payload(payload)

    def test_rejects_coordinate_outside_domain(self):
        payload = valid_payload()
        payload["observations"][0]["x"] = 0.002
        with self.assertRaises(InversePayloadValidationError):
            validate_inverse_payload(payload)

    def test_rejects_invalid_initial_conductivity_and_epochs(self):
        for initial_k in (True, 5.0, 4.99, 40.0, 40.01, math.nan, 10**10000):
            payload = valid_payload()
            payload["config"]["initial_k"] = initial_k
            with self.subTest(initial_k="oversized" if isinstance(initial_k, int) and initial_k > 10**100 else initial_k):
                with self.assertRaises(InversePayloadValidationError):
                    validate_inverse_payload(payload)

        for epochs in (True, 0, -1, 1.5, "100"):
            payload = valid_payload()
            payload["config"]["epochs"] = epochs
            with self.subTest(epochs=epochs):
                with self.assertRaises(InversePayloadValidationError):
                    validate_inverse_payload(payload)

    def test_rejects_unknown_config_fields(self):
        payload = valid_payload()
        payload["config"]["density"] = 8190
        with self.assertRaises(InversePayloadValidationError):
            validate_inverse_payload(payload)


if __name__ == "__main__":
    unittest.main()
