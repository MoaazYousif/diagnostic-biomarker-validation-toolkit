"""Publication-ready SVG figures (vector text, no raster images)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

__all__ = ["make_figures"]

_STYLE = {
    "figure.dpi": 150,
    "savefig.format": "svg",
    "svg.fonttype": "none",  # keep text as text in the SVG
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
}
_COLOUR = "#1b6ca8"
_REFERENCE = "#999999"


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
    return path


def make_figures(
    y_true: np.ndarray,
    y_score: np.ndarray,
    result: dict,
    outdir: str | Path,
) -> list[Path]:
    """Write ROC, precision-recall, calibration and decision-curve SVGs."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with plt.rc_context(_STYLE):
        # --- ROC ------------------------------------------------------- #
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.plot(fpr, tpr, color=_COLOUR, lw=2,
                label=f"Model (AUC = {result['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], color=_REFERENCE, lw=1, ls="--",
                label="Chance")
        for key, marker in (("sensitivity_at_90_specificity", "o"),
                            ("sensitivity_at_95_specificity", "s")):
            point = result[key]
            ax.plot(1 - point["specificity"], point["sensitivity"],
                    marker=marker, color="#c0392b", ms=6, ls="none",
                    label=f"{int(point['target_specificity'] * 100)}% specificity")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("Sensitivity (true positive rate)")
        ax.set_title("Receiver operating characteristic")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        written.append(_save(fig, out / "roc_curve.svg"))

        # --- Precision-recall ------------------------------------------ #
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.plot(recall, precision, color=_COLOUR, lw=2,
                label=f"Model (AP = {result['average_precision']:.3f})")
        ax.axhline(result["observed_prevalence"], color=_REFERENCE, lw=1,
                   ls="--", label="Prevalence (no-skill)")
        ax.set_xlabel("Recall (sensitivity)")
        ax.set_ylabel("Precision (PPV)")
        ax.set_title("Precision-recall curve")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        written.append(_save(fig, out / "precision_recall_curve.svg"))

        # --- Calibration ----------------------------------------------- #
        calibration = pd.DataFrame(result["calibration_table"])
        if not calibration.empty and calibration["count"].sum() > 0:
            populated = calibration[calibration["count"] > 0]
            fig, ax = plt.subplots(figsize=(4.6, 4.2))
            ax.plot([0, 1], [0, 1], color=_REFERENCE, lw=1, ls="--",
                    label="Perfect calibration")
            ax.plot(populated["mean_predicted"], populated["observed_rate"],
                    color=_COLOUR, lw=2, marker="o",
                    label=f"Model (ECE = {result['expected_calibration_error']:.3f})")
            for row in populated.itertuples():
                ax.annotate(str(int(row.count)),
                            (row.mean_predicted, row.observed_rate),
                            textcoords="offset points", xytext=(4, 4),
                            fontsize=7, color="#555555")
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed event rate")
            ax.set_title("Calibration (bin counts annotated)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            written.append(_save(fig, out / "calibration_curve.svg"))

        # --- Decision curve -------------------------------------------- #
        dca = pd.DataFrame(result["decision_curve"])
        if not dca.empty:
            fig, ax = plt.subplots(figsize=(5.2, 4.2))
            ax.plot(dca["threshold_probability"], dca["net_benefit_model"],
                    color=_COLOUR, lw=2, label="Model")
            ax.plot(dca["threshold_probability"], dca["net_benefit_treat_all"],
                    color="#c0392b", lw=1.2, ls="--", label="Treat all")
            ax.plot(dca["threshold_probability"], dca["net_benefit_treat_none"],
                    color=_REFERENCE, lw=1.2, ls=":", label="Treat none")
            ax.set_xlabel("Threshold probability")
            ax.set_ylabel("Net benefit")
            ax.set_title("Decision-curve analysis")
            ax.legend(frameon=False, fontsize=8, loc="upper right")
            written.append(_save(fig, out / "decision_curve.svg"))
    return written
