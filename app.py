"""Streamlit app for the diagnostic biomarker validation toolkit.

Run with::

    pip install -r requirements.txt
    streamlit run app.py

Upload a CSV with ``y_true`` (0/1) and ``y_score`` (predicted probability),
or explore the built-in synthetic example.  The synthetic data are simulated
for demonstration only and are not clinical data.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

# Allow running from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from diagnostic_biomarker_validation import (  # noqa: E402
    InputValidationError,
    evaluate,
    make_synthetic_example,
    validate_inputs,
)
from diagnostic_biomarker_validation.figures import make_figures  # noqa: E402
from diagnostic_biomarker_validation.report import write_html_report  # noqa: E402

st.set_page_config(page_title="Diagnostic Biomarker Validation", layout="wide")
st.title("Diagnostic Biomarker Validation Toolkit")
st.caption(
    "AUC alone is not validation. This app reports operating-point "
    "performance, calibration, decision-curve net benefit, "
    "prevalence-adjusted predictive values, and bootstrap uncertainty."
)
st.warning(
    "Research software only — not a clinical device. Metrics describe the "
    "uploaded evaluation set only; external and prospective validation in "
    "the intended-use population are still required."
)

with st.sidebar:
    st.header("Data")
    source = st.radio(
        "Evaluation data",
        ["Synthetic example (simulated, not clinical data)", "Upload CSV"],
    )
    uploaded = None
    if source == "Upload CSV":
        uploaded = st.file_uploader("CSV with y_true and y_score", type="csv")
    st.header("Settings")
    prevalence = st.slider(
        "Target-population prevalence (for adjusted PPV/NPV)",
        min_value=0.001, max_value=0.50, value=0.05, step=0.001,
        format="%.3f",
    )
    n_bootstrap = st.select_slider(
        "Bootstrap resamples", options=[0, 200, 500, 1000], value=500
    )
    seed = st.number_input("Random seed", value=42, step=1)

if source.startswith("Synthetic"):
    frame = make_synthetic_example(seed=int(seed))
    st.info(
        "Showing the SYNTHETIC example dataset (simulated scores, "
        "not clinical data and not derived from any patient cohort)."
    )
elif uploaded is not None:
    frame = pd.read_csv(uploaded)
else:
    st.stop()

subgroup_col = "subgroup" if "subgroup" in frame.columns else None
try:
    data = validate_inputs(frame, subgroup_col=subgroup_col)
    result = evaluate(
        data,
        prevalence=float(prevalence),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        subgroup_col=subgroup_col,
    )
except InputValidationError as exc:
    st.error(str(exc))
    st.stop()

cols = st.columns(4)
cols[0].metric("ROC AUC", f"{result['roc_auc']:.3f}")
cols[1].metric("Average precision", f"{result['average_precision']:.3f}")
cols[2].metric(
    "Sensitivity @ 90% specificity",
    f"{result['sensitivity_at_90_specificity']['sensitivity']:.3f}",
)
cols[3].metric(
    "Sensitivity @ 95% specificity",
    f"{result['sensitivity_at_95_specificity']['sensitivity']:.3f}",
)
cols = st.columns(4)
cols[0].metric(
    "Specificity @ 90% sensitivity",
    f"{result['specificity_at_90_sensitivity']['specificity']:.3f}",
)
cols[1].metric(
    "Brier score",
    "n/a" if result["brier_score"] is None else f"{result['brier_score']:.3f}",
)
cols[2].metric(
    "PPV at target prevalence",
    f"{result['ppv_npv_at_90_specificity_operating_point']['ppv']:.3f}",
)
cols[3].metric(
    "NPV at target prevalence",
    f"{result['ppv_npv_at_90_specificity_operating_point']['npv']:.3f}",
)
for note in result["notes"]:
    st.info(note)

with tempfile.TemporaryDirectory() as tmp:
    figures = make_figures(
        data["y_true"].to_numpy(dtype=int),
        data["y_score"].to_numpy(dtype=float),
        result,
        Path(tmp) / "figures",
    )
    figure_cols = st.columns(2)
    for i, figure in enumerate(figures):
        with figure_cols[i % 2]:
            st.image(str(figure), caption=figure.stem.replace("_", " "))
    report_path = write_html_report(result, figures, Path(tmp) / "report.html")
    report_html = report_path.read_text(encoding="utf-8")

st.subheader("Threshold table")
st.dataframe(pd.DataFrame(result["threshold_table"]), use_container_width=True)
if result.get("subgroup_metrics"):
    st.subheader("Subgroup performance")
    st.dataframe(pd.DataFrame(result["subgroup_metrics"]), use_container_width=True)
if result["bootstrap_cis"]:
    st.subheader("Bootstrap 95% confidence intervals")
    st.dataframe(
        pd.DataFrame(result["bootstrap_cis"]).T, use_container_width=True
    )

st.download_button(
    "Download metrics (JSON)",
    data=json.dumps(result, indent=2),
    file_name="metrics.json",
    mime="application/json",
)
st.download_button(
    "Download HTML report",
    data=io.BytesIO(report_html.encode("utf-8")),
    file_name="report.html",
    mime="text/html",
)
