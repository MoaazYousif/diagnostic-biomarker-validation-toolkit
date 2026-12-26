"""Hand-checkable correctness tests for the core metrics."""

import math

import numpy as np
import pandas as pd
import pytest

from diagnostic_biomarker_validation import (
    bootstrap_cis,
    brier_score,
    calibration_table,
    confusion_at_threshold,
    decision_curve,
    evaluate,
    expected_calibration_error,
    make_synthetic_example,
    prevalence_adjusted_ppv_npv,
    sensitivity_at_specificity,
    specificity_at_sensitivity,
)

# Classic textbook example: one of four positive-negative pairs is misranked.
Y = [0, 0, 1, 1]
S = [0.1, 0.4, 0.35, 0.8]


def test_roc_auc_hand_checked():
    result = evaluate(
        pd.DataFrame({"y_true": Y, "y_score": S}), n_bootstrap=0
    )
    assert result["roc_auc"] == pytest.approx(0.75)
    # AP: precisions at the two positives are 1/2 (score .35, rank 3 of
    # descending order .8, .4, .35, .1 -> wait: .8 first) -> (1 + 2/3) / 2.
    assert result["average_precision"] == pytest.approx((1.0 + 2 / 3) / 2)


def test_perfect_and_chance_discrimination():
    perfect = evaluate(
        pd.DataFrame({"y_true": [0, 0, 1, 1], "y_score": [0.1, 0.2, 0.8, 0.9]}),
        n_bootstrap=0,
    )
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["sensitivity_at_95_specificity"]["sensitivity"] == 1.0


def test_confusion_at_threshold():
    row = confusion_at_threshold(Y, S, 0.4)
    # Predicted positive: scores 0.4 (y=0) and 0.8 (y=1).
    assert (row["tp"], row["fp"], row["tn"], row["fn"]) == (1, 1, 1, 1)
    assert row["sensitivity"] == pytest.approx(0.5)
    assert row["specificity"] == pytest.approx(0.5)
    assert row["ppv"] == pytest.approx(0.5)
    assert row["accuracy"] == pytest.approx(0.5)
    assert row["f1"] == pytest.approx(0.5)


def test_sensitivity_at_fixed_specificity():
    # 100 negatives scored 0.01..1.00 step .01 is awkward; use explicit data:
    # 10 negatives, 10 positives. At specificity >= 0.9 at most 1 FP allowed.
    y = [0] * 10 + [1] * 10
    s = [0.05 * i for i in range(10)] + [0.55] * 8 + [0.2, 0.1]
    point = sensitivity_at_specificity(y, s, 0.90)
    # Threshold 0.55: FP = negatives >= .55 -> none (max neg 0.45), TP = 8.
    assert point["sensitivity"] == pytest.approx(0.8)
    assert point["specificity"] >= 0.90


def test_specificity_at_fixed_sensitivity():
    y = [0] * 10 + [1] * 10
    s = [0.05 * i for i in range(10)] + [0.55] * 9 + [0.1]
    point = specificity_at_sensitivity(y, s, 0.90)
    # Threshold 0.55 keeps sensitivity 0.9 with no false positives.
    assert point["specificity"] == pytest.approx(1.0)
    assert point["sensitivity"] >= 0.90


def test_prevalence_adjustment_hand_checked():
    adjusted = prevalence_adjusted_ppv_npv(0.8, 0.9, 0.10)
    # PPV = .08 / (.08 + .09); NPV = .81 / (.81 + .02)
    assert adjusted["ppv"] == pytest.approx(0.08 / 0.17)
    assert adjusted["npv"] == pytest.approx(0.81 / 0.83)
    # Lower prevalence must lower PPV and raise NPV.
    screening = prevalence_adjusted_ppv_npv(0.8, 0.9, 0.01)
    assert screening["ppv"] < adjusted["ppv"]
    assert screening["npv"] > adjusted["npv"]


def test_prevalence_adjustment_rejects_bad_inputs():
    with pytest.raises(ValueError):
        prevalence_adjusted_ppv_npv(0.8, 0.9, 0.0)
    with pytest.raises(ValueError):
        prevalence_adjusted_ppv_npv(1.2, 0.9, 0.1)


def test_brier_and_calibration_hand_checked():
    assert brier_score([0, 1], [0.25, 0.75]) == pytest.approx(0.0625)
    table = calibration_table([0, 0, 1, 1], [0.05, 0.15, 0.85, 0.95], n_bins=10)
    populated = table[table["count"] > 0]
    assert populated["count"].sum() == 4
    # Each populated bin: |mean predicted - observed| = .05, .15, .15, .05
    assert expected_calibration_error(table) == pytest.approx(0.10)


def test_decision_curve_hand_checked():
    # n=4, prevalence .5. At pt=.5, odds=1: only score .8 is predicted
    # positive, so TP=1, FP=0 -> NB = .25. Treat-all NB = .5 - .5*1 = 0.
    dca = decision_curve(Y, S, thresholds=[0.5])
    row = dca.iloc[0]
    assert row["net_benefit_model"] == pytest.approx(0.25)
    assert row["net_benefit_treat_all"] == pytest.approx(0.0)
    assert row["net_benefit_treat_none"] == 0.0
    # At pt=.2, odds=.25: predicted positive scores .4,.35,.8 -> TP=2, FP=1
    # NB = 2/4 - (1/4)(.25) = .4375; treat-all = .5 - .5*.25 = .375.
    dca = decision_curve(Y, S, thresholds=[0.2])
    row = dca.iloc[0]
    assert row["net_benefit_model"] == pytest.approx(0.4375)
    assert row["net_benefit_treat_all"] == pytest.approx(0.375)


def test_bootstrap_reproducible_and_ordered():
    frame = make_synthetic_example(n=200, seed=7)
    first = bootstrap_cis(frame["y_true"], frame["y_score"],
                          n_bootstrap=50, seed=123)
    second = bootstrap_cis(frame["y_true"], frame["y_score"],
                           n_bootstrap=50, seed=123)
    assert first == second
    auc_ci = first["roc_auc"]
    assert 0.0 <= auc_ci["ci_lower"] <= auc_ci["ci_upper"] <= 1.0
    assert auc_ci["n_bootstrap"] == 50


def test_evaluate_full_battery_on_synthetic():
    frame = make_synthetic_example(n=400, seed=42)
    result = evaluate(frame, prevalence=0.05, n_bootstrap=50,
                      seed=42, subgroup_col="subgroup")
    assert result["n"] == 400
    assert 0.5 < result["roc_auc"] < 1.0
    assert result["target_prevalence"] == pytest.approx(0.05)
    assert result["target_prevalence_source"] == "user specified"
    assert len(result["threshold_table"]) == 9
    assert len(result["calibration_table"]) == 10
    assert len(result["decision_curve"]) == 50
    assert len(result["subgroup_metrics"]) == 2
    assert result["brier_score"] is not None
    assert "roc_auc" in result["bootstrap_cis"]
    # Threshold table carries prevalence-adjusted predictive values.
    row = result["threshold_table"][4]
    expected = prevalence_adjusted_ppv_npv(
        row["sensitivity"], row["specificity"], 0.05
    )
    assert row["ppv_at_target_prevalence"] == pytest.approx(expected["ppv"])


def test_non_probability_scores_skip_probability_metrics():
    frame = pd.DataFrame({"y_true": [0, 0, 1, 1],
                          "y_score": [-2.0, -0.5, 0.5, 3.0]})
    result = evaluate(frame, n_bootstrap=0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["brier_score"] is None
    assert result["calibration_table"] == []
    assert result["notes"]  # explains why probability metrics are absent


def test_synthetic_example_is_labelled_and_seeded():
    frame = make_synthetic_example(n=100, seed=1)
    assert set(frame["data_source"]) == {"SYNTHETIC_EXAMPLE_NOT_CLINICAL_DATA"}
    again = make_synthetic_example(n=100, seed=1)
    pd.testing.assert_frame_equal(frame, again)
    assert set(frame["y_true"]) == {0, 1}
    assert frame["y_score"].between(0, 1).all()
    assert not math.isnan(frame["y_score"].mean())
    assert np.isfinite(frame["y_score"]).all()
