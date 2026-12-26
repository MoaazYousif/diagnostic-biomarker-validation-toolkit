"""Input-schema validation tests: bad inputs must fail loudly and clearly."""

import pandas as pd
import pytest

from diagnostic_biomarker_validation import InputValidationError, validate_inputs


def test_valid_input_passes_and_is_typed():
    frame = pd.DataFrame({"y_true": [0, 1], "y_score": [0.2, 0.9]})
    cleaned = validate_inputs(frame)
    assert cleaned["y_true"].dtype.kind == "i"
    assert cleaned["y_score"].dtype.kind == "f"


@pytest.mark.parametrize(
    "frame, message",
    [
        (pd.DataFrame({"y_score": [0.2, 0.9]}), "Missing required column"),
        (pd.DataFrame({"y_true": [0, 1]}), "Missing required column"),
        (pd.DataFrame({"y_true": [], "y_score": []}), "empty"),
        (pd.DataFrame({"y_true": [1, 1], "y_score": [0.2, 0.9]}), "only one class"),
        (pd.DataFrame({"y_true": [0, 2], "y_score": [0.2, 0.9]}), "binary"),
        (pd.DataFrame({"y_true": [0, None], "y_score": [0.2, 0.9]}), "missing"),
        (pd.DataFrame({"y_true": [0, 1], "y_score": [0.2, None]}), "missing"),
        (pd.DataFrame({"y_true": [0, 1], "y_score": ["low", "high"]}), "missing"),
        (
            pd.DataFrame({"y_true": [0, 1], "y_score": [0.2, float("inf")]}),
            "infinite",
        ),
    ],
)
def test_invalid_inputs_raise_clear_errors(frame, message):
    with pytest.raises(InputValidationError, match=message):
        validate_inputs(frame)


def test_missing_subgroup_column_is_reported():
    frame = pd.DataFrame({"y_true": [0, 1], "y_score": [0.2, 0.9]})
    with pytest.raises(InputValidationError, match="subgroup"):
        validate_inputs(frame, subgroup_col="subgroup")
