"""Core validation metrics for diagnostic biomarker / risk-score models.

Design principle: a single AUC value is never reported on its own.  Every
evaluation also reports performance at clinically interpretable operating
points, calibration, decision-curve net benefit, and predictive values
adjusted to an explicit disease prevalence, each with bootstrap uncertainty
where applicable.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = [
    "InputValidationError",
    "validate_inputs",
    "confusion_at_threshold",
    "threshold_table",
    "sensitivity_at_specificity",
    "specificity_at_sensitivity",
    "prevalence_adjusted_ppv_npv",
    "calibration_table",
    "expected_calibration_error",
    "brier_score",
    "decision_curve",
    "bootstrap_cis",
    "subgroup_metrics",
    "evaluate",
]


class InputValidationError(ValueError):
    """Raised when evaluation input data do not meet the required schema."""


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def validate_inputs(
    df: pd.DataFrame,
    *,
    y_true_col: str = "y_true",
    y_score_col: str = "y_score",
    subgroup_col: str | None = None,
) -> pd.DataFrame:
    """Validate an evaluation dataframe and return a cleaned copy.

    Required columns are ``y_true`` (binary 0/1, both classes present) and
    ``y_score`` (finite numeric; higher means more likely positive).  Scores
    inside [0, 1] are treated as predicted probabilities and enable the
    calibration / Brier / decision-curve analyses; scores outside that range
    are accepted for discrimination and threshold analyses only, and the
    probability-based metrics are reported as unavailable rather than being
    computed on a meaningless scale.
    """
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError("Input must be a pandas DataFrame / CSV table.")
    if df.empty:
        raise InputValidationError("Input table is empty: no evaluation rows found.")

    missing = [c for c in (y_true_col, y_score_col) if c not in df.columns]
    if subgroup_col is not None and subgroup_col not in df.columns:
        missing.append(subgroup_col)
    if missing:
        raise InputValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected at least '{y_true_col}' and '{y_score_col}'."
        )

    out = df.copy()

    y_true = pd.to_numeric(out[y_true_col], errors="coerce")
    if y_true.isna().any():
        raise InputValidationError(
            f"Column '{y_true_col}' contains missing or non-numeric values."
        )
    unique = sorted(y_true.unique().tolist())
    if not set(unique).issubset({0, 1}):
        raise InputValidationError(
            f"Column '{y_true_col}' must be binary coded 0/1; found values {unique}."
        )
    if len(unique) < 2:
        raise InputValidationError(
            f"Column '{y_true_col}' contains only one class ({unique}); "
            "discrimination metrics require both positive and negative cases."
        )

    y_score = pd.to_numeric(out[y_score_col], errors="coerce")
    if y_score.isna().any():
        raise InputValidationError(
            f"Column '{y_score_col}' contains missing or non-numeric values."
        )
    if not np.isfinite(y_score.to_numpy(dtype=float)).all():
        raise InputValidationError(
            f"Column '{y_score_col}' contains infinite values."
        )

    out[y_true_col] = y_true.astype(int)
    out[y_score_col] = y_score.astype(float)
    return out


def _is_probability(scores: np.ndarray) -> bool:
    return bool(np.all((scores >= 0.0) & (scores <= 1.0)))


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


# --------------------------------------------------------------------------- #
# Threshold-based metrics
# --------------------------------------------------------------------------- #
def confusion_at_threshold(
    y_true: Sequence[int], y_score: Sequence[float], threshold: float
) -> dict[str, float]:
    """Confusion-matrix counts and derived metrics at one threshold.

    A case is predicted positive when ``y_score >= threshold``.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    ppv = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    accuracy = _safe_div(tp + tn, tp + fp + tn + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "accuracy": accuracy,
        "f1": f1,
        "youden_j": sensitivity + specificity - 1.0,
    }


def threshold_table(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Metrics across a grid of thresholds (default 0.10, 0.20, ..., 0.90)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.1, 1.0, 0.1), 2)
    rows = [confusion_at_threshold(y_true, y_score, float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def _operating_points(y: np.ndarray, s: np.ndarray) -> list[dict[str, float]]:
    """Sensitivity/specificity at every distinct observed score threshold.

    Computed in one sorted pass (cumulative TP/FP) rather than by rescanning
    the data per threshold, so bootstrap resampling stays fast.
    """
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    n_pos = int(tp[-1])
    n_neg = int(fp[-1])
    # Keep only the last position of each distinct score value: predicting
    # positive at threshold t includes every case scoring exactly t.
    distinct_end = np.flatnonzero(
        np.concatenate([s_sorted[:-1] != s_sorted[1:], [True]])
    )
    return [
        {
            "threshold": float(s_sorted[i]),
            "sensitivity": float(tp[i] / n_pos) if n_pos else float("nan"),
            "specificity": float((n_neg - fp[i]) / n_neg) if n_neg else float("nan"),
        }
        for i in distinct_end
    ]


def sensitivity_at_specificity(
    y_true: Sequence[int], y_score: Sequence[float], target_specificity: float
) -> dict[str, float]:
    """Highest sensitivity achievable while specificity >= target.

    Among thresholds meeting the specificity constraint, the one with the
    highest sensitivity is chosen; ties are broken by higher specificity.
    """
    if not 0.0 < target_specificity <= 1.0:
        raise ValueError("target_specificity must be in (0, 1].")
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    return _sensitivity_from_points(
        _operating_points(y, s), target_specificity
    )


def _sensitivity_from_points(points, target_specificity):
    candidates = [p for p in points if p["specificity"] >= target_specificity]
    if not candidates:
        # Only the trivial "predict nobody positive" rule reaches the target.
        return {
            "target_specificity": float(target_specificity),
            "sensitivity": 0.0,
            "specificity": 1.0,
            "threshold": float("inf"),
        }
    best = max(candidates, key=lambda p: (p["sensitivity"], p["specificity"]))
    return {
        "target_specificity": float(target_specificity),
        "sensitivity": float(best["sensitivity"]),
        "specificity": float(best["specificity"]),
        "threshold": float(best["threshold"]),
    }


def specificity_at_sensitivity(
    y_true: Sequence[int], y_score: Sequence[float], target_sensitivity: float
) -> dict[str, float]:
    """Highest specificity achievable while sensitivity >= target."""
    if not 0.0 < target_sensitivity <= 1.0:
        raise ValueError("target_sensitivity must be in (0, 1].")
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    return _specificity_from_points(
        _operating_points(y, s), target_sensitivity, float(np.min(s))
    )


def _specificity_from_points(points, target_sensitivity, min_score):
    candidates = [p for p in points if p["sensitivity"] >= target_sensitivity]
    if not candidates:  # pragma: no cover - threshold=min(score) always qualifies
        return {
            "target_sensitivity": float(target_sensitivity),
            "specificity": 0.0,
            "sensitivity": 1.0,
            "threshold": float(min_score),
        }
    best = max(candidates, key=lambda p: (p["specificity"], p["sensitivity"]))
    return {
        "target_sensitivity": float(target_sensitivity),
        "specificity": float(best["specificity"]),
        "sensitivity": float(best["sensitivity"]),
        "threshold": float(best["threshold"]),
    }


# --------------------------------------------------------------------------- #
# Prevalence-adjusted predictive values
# --------------------------------------------------------------------------- #
def prevalence_adjusted_ppv_npv(
    sensitivity: float, specificity: float, prevalence: float
) -> dict[str, float]:
    """PPV/NPV transported to a population with the given prevalence.

    Predictive values observed in an enriched case-control or referral
    cohort do not transfer to a screening population.  This applies Bayes'
    rule to sensitivity/specificity at an explicitly stated prevalence.
    """
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be strictly between 0 and 1.")
    for name, value in (("sensitivity", sensitivity), ("specificity", specificity)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")
    ppv = _safe_div(
        sensitivity * prevalence,
        sensitivity * prevalence + (1.0 - specificity) * (1.0 - prevalence),
    )
    npv = _safe_div(
        specificity * (1.0 - prevalence),
        specificity * (1.0 - prevalence) + (1.0 - sensitivity) * prevalence,
    )
    return {"prevalence": float(prevalence), "ppv": ppv, "npv": npv}


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def brier_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Mean squared error of probabilistic predictions (lower is better)."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    return float(np.mean((s - y) ** 2))


def calibration_table(
    y_true: Sequence[int], y_score: Sequence[float], n_bins: int = 10
) -> pd.DataFrame:
    """Equal-width calibration bins over [0, 1] (last bin inclusive)."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    if not _is_probability(s):
        raise ValueError("Calibration requires predicted probabilities in [0, 1].")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize with right=False puts 1.0 in the overflow bin; clip it back.
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        rows.append(
            {
                "bin": b + 1,
                "bin_lower": float(edges[b]),
                "bin_upper": float(edges[b + 1]),
                "count": count,
                "mean_predicted": float(s[mask].mean()) if count else float("nan"),
                "observed_rate": float(y[mask].mean()) if count else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(calibration: pd.DataFrame) -> float:
    """Count-weighted mean |mean predicted - observed rate| across bins."""
    total = calibration["count"].sum()
    if total == 0:
        return float("nan")
    populated = calibration[calibration["count"] > 0]
    return float(
        np.sum(
            populated["count"]
            * (populated["mean_predicted"] - populated["observed_rate"]).abs()
        )
        / total
    )


# --------------------------------------------------------------------------- #
# Decision-curve analysis
# --------------------------------------------------------------------------- #
def decision_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Net benefit of using the model vs. treat-all / treat-none strategies.

    Net benefit at threshold probability ``pt`` is
    ``TP/n - (FP/n) * pt / (1 - pt)`` (Vickers & Elkin, 2006).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    if not _is_probability(s):
        raise ValueError("Decision-curve analysis requires probabilities in [0, 1].")
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 0.51, 0.01), 2)
    n = len(y)
    prevalence = float(y.mean())
    rows = []
    for pt in thresholds:
        pt = float(pt)
        if not 0.0 < pt < 1.0:
            raise ValueError("Decision-curve thresholds must be in (0, 1).")
        counts = confusion_at_threshold(y, s, pt)
        odds = pt / (1.0 - pt)
        rows.append(
            {
                "threshold_probability": pt,
                "net_benefit_model": counts["tp"] / n - (counts["fp"] / n) * odds,
                "net_benefit_treat_all": prevalence - (1.0 - prevalence) * odds,
                "net_benefit_treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Bootstrap uncertainty
# --------------------------------------------------------------------------- #
def _headline_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    points = _operating_points(y, s)
    metrics = {
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "sensitivity_at_90_specificity": _sensitivity_from_points(points, 0.90)[
            "sensitivity"
        ],
        "sensitivity_at_95_specificity": _sensitivity_from_points(points, 0.95)[
            "sensitivity"
        ],
        "specificity_at_90_sensitivity": _specificity_from_points(
            points, 0.90, float(np.min(s))
        )["specificity"],
    }
    if _is_probability(s):
        metrics["brier_score"] = brier_score(y, s)
    return metrics


def bootstrap_cis(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Stratified (within-class) bootstrap percentile confidence intervals.

    Resampling within each class preserves the evaluation-set prevalence.
    The fixed default seed makes every reported interval reproducible.
    """
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10.")
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    draws: dict[str, list[float]] = {}
    for _ in range(n_bootstrap):
        idx = np.concatenate(
            [rng.choice(pos, size=len(pos), replace=True),
             rng.choice(neg, size=len(neg), replace=True)]
        )
        for name, value in _headline_metrics(y[idx], s[idx]).items():
            draws.setdefault(name, []).append(value)
    result: dict[str, dict[str, float]] = {}
    for name, values in draws.items():
        arr = np.asarray(values, dtype=float)
        result[name] = {
            "ci_lower": float(np.quantile(arr, alpha / 2)),
            "ci_upper": float(np.quantile(arr, 1 - alpha / 2)),
            "bootstrap_mean": float(arr.mean()),
            "bootstrap_sd": float(arr.std(ddof=1)),
            "n_bootstrap": int(n_bootstrap),
        }
    return result


# --------------------------------------------------------------------------- #
# Subgroups
# --------------------------------------------------------------------------- #
def subgroup_metrics(
    df: pd.DataFrame,
    subgroup_col: str,
    *,
    y_true_col: str = "y_true",
    y_score_col: str = "y_score",
) -> pd.DataFrame:
    """Per-subgroup discrimination; AUC is left blank for single-class groups."""
    rows = []
    for group, part in df.groupby(subgroup_col, dropna=False):
        y = part[y_true_col].to_numpy(dtype=int)
        s = part[y_score_col].to_numpy(dtype=float)
        both = len(np.unique(y)) == 2
        rows.append(
            {
                "subgroup": str(group),
                "n": int(len(part)),
                "n_positive": int(y.sum()),
                "prevalence": float(y.mean()),
                "roc_auc": float(roc_auc_score(y, s)) if both else float("nan"),
                "average_precision": (
                    float(average_precision_score(y, s)) if both else float("nan")
                ),
                "brier_score": brier_score(y, s) if _is_probability(s) else float("nan"),
                "note": "" if both else "single class: AUC not estimable",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Full evaluation
# --------------------------------------------------------------------------- #
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def evaluate(
    df: pd.DataFrame,
    *,
    prevalence: float | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    subgroup_col: str | None = None,
    n_calibration_bins: int = 10,
) -> dict[str, Any]:
    """Run the full validation battery on an evaluation dataframe.

    ``prevalence`` is the target-population prevalence used for adjusted
    PPV/NPV; when omitted, the evaluation-set prevalence is used and labelled
    as such.  Returns a JSON-serialisable dict; tabular outputs are returned
    as lists of records under ``threshold_table``, ``calibration_table``,
    ``decision_curve`` and (when requested) ``subgroup_metrics``.
    """
    data = validate_inputs(df, subgroup_col=subgroup_col)
    y = data["y_true"].to_numpy(dtype=int)
    s = data["y_score"].to_numpy(dtype=float)
    is_prob = _is_probability(s)
    observed_prevalence = float(y.mean())
    target_prevalence = observed_prevalence if prevalence is None else float(prevalence)

    sens90 = sensitivity_at_specificity(y, s, 0.90)
    sens95 = sensitivity_at_specificity(y, s, 0.95)
    spec90 = specificity_at_sensitivity(y, s, 0.90)

    thresholds = threshold_table(y, s)
    # Prevalence-adjusted predictive values at each tabulated threshold.
    adjusted = [
        prevalence_adjusted_ppv_npv(r.sensitivity, r.specificity, target_prevalence)
        for r in thresholds.itertuples()
    ]
    thresholds["ppv_at_target_prevalence"] = [a["ppv"] for a in adjusted]
    thresholds["npv_at_target_prevalence"] = [a["npv"] for a in adjusted]

    if is_prob:
        calibration = calibration_table(y, s, n_bins=n_calibration_bins)
        dca = decision_curve(y, s)
        brier: float | None = brier_score(y, s)
        ece: float | None = expected_calibration_error(calibration)
    else:
        calibration = pd.DataFrame(
            columns=["bin", "bin_lower", "bin_upper", "count",
                     "mean_predicted", "observed_rate"]
        )
        dca = pd.DataFrame(
            columns=["threshold_probability", "net_benefit_model",
                     "net_benefit_treat_all", "net_benefit_treat_none"]
        )
        brier = None
        ece = None

    result: dict[str, Any] = {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int(len(y) - y.sum()),
        "observed_prevalence": observed_prevalence,
        "target_prevalence": target_prevalence,
        "target_prevalence_source": (
            "evaluation set" if prevalence is None else "user specified"
        ),
        "scores_are_probabilities": is_prob,
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "brier_score": brier,
        "expected_calibration_error": ece,
        "sensitivity_at_90_specificity": sens90,
        "sensitivity_at_95_specificity": sens95,
        "specificity_at_90_sensitivity": spec90,
        "ppv_npv_at_90_specificity_operating_point": prevalence_adjusted_ppv_npv(
            sens90["sensitivity"], sens90["specificity"], target_prevalence
        ),
        "bootstrap_cis": (
            bootstrap_cis(y, s, n_bootstrap=n_bootstrap, seed=seed)
            if n_bootstrap and n_bootstrap > 0
            else {}
        ),
        "threshold_table": thresholds.to_dict(orient="records"),
        "calibration_table": calibration.to_dict(orient="records"),
        "decision_curve": dca.to_dict(orient="records"),
        "notes": (
            []
            if is_prob
            else [
                "y_score values fall outside [0, 1]; calibration, Brier score "
                "and decision-curve analysis require predicted probabilities "
                "and were not computed."
            ]
        ),
    }
    if subgroup_col is not None:
        result["subgroup_metrics"] = subgroup_metrics(
            data, subgroup_col
        ).to_dict(orient="records")
    return _jsonable(result)
