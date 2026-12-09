
import pytest

from backend.app.api.validation import (
    PayloadValidationError,
    validate_prediction_payload,
)


# --------------------------------------------------
# 1. Valid payload tests
# --------------------------------------------------

def test_valid_single_point():
    payload = {
        "x": -0.03,
        "y": 0.015,
        "z": 0.01,
        "t": 2.5,
    }

    result = validate_prediction_payload(payload)

    assert len(result) == 1
    assert result[0]["x"] == -0.03
    assert result[0]["y"] == 0.015
    assert result[0]["z"] == 0.01
    assert result[0]["t"] == 2.5


def test_valid_batch():
    payload = {
        "coordinates": [
            {
                "x": -0.03,
                "y": 0.015,
                "z": 0.01,
                "t": 2.5,
            },
            {
                "x": 0.0,
                "y": 0.02,
                "z": 0.015,
                "t": 5.0,
            },
        ]
    }

    result = validate_prediction_payload(payload)

    assert len(result) == 2


# --------------------------------------------------
# 2. Invalid time tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "bad_time",
    [-1, 11, float("nan"), float("inf")]
)
def test_invalid_time(bad_time):
    payload = {
        "x": -0.03,
        "y": 0.015,
        "z": 0.01,
        "t": bad_time,
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)


# --------------------------------------------------
# 3. Invalid coordinate tests
# --------------------------------------------------

def test_boolean_coordinate_rejected():
    payload = {
        "x": True,
        "y": 0.015,
        "z": 0.01,
        "t": 2.5,
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)


def test_out_of_domain_coordinate_rejected():
    payload = {
        "x": 5.0,
        "y": 0.015,
        "z": 0.01,
        "t": 2.5,
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)


def test_missing_coordinate_rejected():
    payload = {
        "x": -0.03,
        "y": 0.015,
        "t": 2.5,
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)


# --------------------------------------------------
# 4. Batch validation tests
# --------------------------------------------------

def test_empty_batch_rejected():
    with pytest.raises(PayloadValidationError):
        validate_prediction_payload({
            "coordinates": []
        })


# --------------------------------------------------
# 5. Unknown field validation
# --------------------------------------------------

def test_unknown_top_level_field_rejected():
    payload = {
        "x": -0.03,
        "y": 0.015,
        "z": 0.01,
        "t": 2.5,
        "extra": "invalid",
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)


def test_unknown_option_rejected():
    payload = {
        "x": -0.03,
        "y": 0.015,
        "z": 0.01,
        "t": 2.5,
        "options": {
            "unknown": True
        },
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)


# --------------------------------------------------
# 6. Domain bounds options
# --------------------------------------------------

def test_spatial_bounds_can_be_disabled():
    payload = {
        "x": 5.0,
        "y": 0.015,
        "z": 0.01,
        "t": 2.5,
        "options": {
            "enforce_domain_bounds": False
        },
    }

    result = validate_prediction_payload(payload)

    assert result[0]["x"] == 5.0


def test_time_bounds_cannot_be_disabled():
    payload = {
        "x": 5.0,
        "y": 0.015,
        "z": 0.01,
        "t": 11.0,
        "options": {
            "enforce_domain_bounds": False
        },
    }

    with pytest.raises(PayloadValidationError):
        validate_prediction_payload(payload)
