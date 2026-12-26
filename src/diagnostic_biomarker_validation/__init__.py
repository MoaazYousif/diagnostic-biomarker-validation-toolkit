"""Diagnostic biomarker validation toolkit.

Honest evaluation of diagnostic biomarker / risk-score models: discrimination
is always reported alongside operating-point performance, calibration,
decision-curve net benefit, prevalence-adjusted predictive values, and
bootstrap uncertainty.
"""

from .core import (
    InputValidationError,
    bootstrap_cis,
    brier_score,
    calibration_table,
    confusion_at_threshold,
    decision_curve,
    evaluate,
    expected_calibration_error,
    prevalence_adjusted_ppv_npv,
    sensitivity_at_specificity,
    specificity_at_sensitivity,
    subgroup_metrics,
    threshold_table,
    validate_inputs,
)
from .data import make_synthetic_example

__version__ = "0.1.0"

__all__ = [
    "InputValidationError",
    "bootstrap_cis",
    "brier_score",
    "calibration_table",
    "confusion_at_threshold",
    "decision_curve",
    "evaluate",
    "expected_calibration_error",
    "make_synthetic_example",
    "prevalence_adjusted_ppv_npv",
    "sensitivity_at_specificity",
    "specificity_at_sensitivity",
    "subgroup_metrics",
    "threshold_table",
    "validate_inputs",
    "__version__",
]
