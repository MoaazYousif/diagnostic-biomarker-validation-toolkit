"""Self-contained HTML validation report (figures embedded as inline SVG)."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

__all__ = ["write_html_report", "write_outputs"]


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "not available"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _ci(result: dict, metric: str) -> str:
    ci = result.get("bootstrap_cis", {}).get(metric)
    if not ci:
        return ""
    return f" (95% CI {_fmt(ci['ci_lower'])}-{_fmt(ci['ci_upper'])})"


def _table(records: list[dict], columns: list[tuple[str, str]]) -> str:
    if not records:
        return "<p><em>Not available for these inputs.</em></p>"
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body_rows = []
    for record in records:
        cells = "".join(
            f"<td>{_fmt(record.get(key))}</td>" for key, _ in columns
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def write_html_report(
    result: dict, figure_paths: list[Path], path: str | Path
) -> Path:
    """Write a single-file HTML report with inline SVG figures."""
    path = Path(path)
    sens90 = result["sensitivity_at_90_specificity"]
    sens95 = result["sensitivity_at_95_specificity"]
    spec90 = result["specificity_at_90_sensitivity"]
    adjusted = result["ppv_npv_at_90_specificity_operating_point"]

    figures_html = []
    for figure in figure_paths:
        svg = Path(figure).read_text(encoding="utf-8")
        # Strip the XML declaration / doctype so the SVG can sit inline.
        start = svg.find("<svg")
        figures_html.append(
            f"<figure>{svg[start:] if start >= 0 else ''}"
            f"<figcaption>{html.escape(Path(figure).stem.replace('_', ' '))}"
            "</figcaption></figure>"
        )

    notes = "".join(
        f"<li>{html.escape(note)}</li>" for note in result.get("notes", [])
    )
    subgroup_html = ""
    if result.get("subgroup_metrics"):
        subgroup_html = "<h2>Subgroup performance</h2>" + _table(
            result["subgroup_metrics"],
            [("subgroup", "Subgroup"), ("n", "n"),
             ("n_positive", "Positives"), ("prevalence", "Prevalence"),
             ("roc_auc", "ROC AUC"), ("average_precision", "Avg. precision"),
             ("brier_score", "Brier"), ("note", "Note")],
        )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Diagnostic biomarker validation report</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 960px;
       padding: 0 1rem; color: #1a1a1a; line-height: 1.5; }}
table {{ border-collapse: collapse; margin: 1rem 0; font-size: 0.9rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
figure {{ display: inline-block; margin: 0.5rem; vertical-align: top; }}
figcaption {{ text-align: center; color: #555; font-size: 0.85rem;
              text-transform: capitalize; }}
.caveat {{ background: #fdf3e3; border-left: 4px solid #d9930d;
           padding: 0.75rem 1rem; }}
</style>
</head>
<body>
<h1>Diagnostic biomarker validation report</h1>
<p>Evaluation set: n = {result['n']} ({result['n_positive']} positive,
{result['n_negative']} negative); observed prevalence
{_fmt(result['observed_prevalence'])}. Predictive values below are adjusted
to a target prevalence of {_fmt(result['target_prevalence'])}
({html.escape(result['target_prevalence_source'])}).</p>

<h2>Headline metrics</h2>
<ul>
<li>ROC AUC: <strong>{_fmt(result['roc_auc'])}</strong>{_ci(result, 'roc_auc')}</li>
<li>Average precision (PR AUC): <strong>{_fmt(result['average_precision'])}</strong>{_ci(result, 'average_precision')}</li>
<li>Sensitivity at 90% specificity: <strong>{_fmt(sens90['sensitivity'])}</strong>
(achieved specificity {_fmt(sens90['specificity'])}, threshold {_fmt(sens90['threshold'])}){_ci(result, 'sensitivity_at_90_specificity')}</li>
<li>Sensitivity at 95% specificity: <strong>{_fmt(sens95['sensitivity'])}</strong>
(achieved specificity {_fmt(sens95['specificity'])}, threshold {_fmt(sens95['threshold'])}){_ci(result, 'sensitivity_at_95_specificity')}</li>
<li>Specificity at 90% sensitivity: <strong>{_fmt(spec90['specificity'])}</strong>
(achieved sensitivity {_fmt(spec90['sensitivity'])}, threshold {_fmt(spec90['threshold'])}){_ci(result, 'specificity_at_90_sensitivity')}</li>
<li>Brier score: <strong>{_fmt(result['brier_score'])}</strong>{_ci(result, 'brier_score')}</li>
<li>Expected calibration error: <strong>{_fmt(result['expected_calibration_error'])}</strong></li>
<li>At the 90%-specificity operating point and target prevalence:
PPV <strong>{_fmt(adjusted['ppv'])}</strong>, NPV <strong>{_fmt(adjusted['npv'])}</strong></li>
</ul>
{f"<ul>{notes}</ul>" if notes else ""}

<h2>Figures</h2>
{''.join(figures_html)}

<h2>Threshold table</h2>
{_table(result['threshold_table'],
        [('threshold', 'Threshold'), ('sensitivity', 'Sensitivity'),
         ('specificity', 'Specificity'), ('ppv', 'PPV (observed)'),
         ('npv', 'NPV (observed)'),
         ('ppv_at_target_prevalence', 'PPV (target prevalence)'),
         ('npv_at_target_prevalence', 'NPV (target prevalence)'),
         ('accuracy', 'Accuracy'), ('f1', 'F1')])}

<h2>Calibration</h2>
{_table(result['calibration_table'],
        [('bin', 'Bin'), ('bin_lower', 'Lower'), ('bin_upper', 'Upper'),
         ('count', 'Count'), ('mean_predicted', 'Mean predicted'),
         ('observed_rate', 'Observed rate')])}

{subgroup_html}

<div class="caveat">
<h2>Interpretation caveats</h2>
<p>These metrics describe performance <strong>on this evaluation set
only</strong>. They do not establish clinical validity: independent external
validation, and ideally prospective evaluation in the intended-use
population, are still required before any clinical claim. Operating points
selected on the same data used to evaluate them are optimistic. This report
was produced by a research software toolkit; it is not a clinical device and
must not be used for patient care decisions.</p>
</div>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")
    return path


def write_outputs(result: dict, outdir: str | Path) -> dict[str, Path]:
    """Write metrics JSON/CSV and the tabular CSV outputs."""
    import json

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    json_path = out / "metrics.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    paths["metrics_json"] = json_path

    flat: dict[str, object] = {}
    for key, value in result.items():
        if isinstance(value, dict) and key != "bootstrap_cis":
            for sub_key, sub_value in value.items():
                flat[f"{key}.{sub_key}"] = sub_value
        elif key == "bootstrap_cis":
            for metric, ci in value.items():
                for sub_key, sub_value in ci.items():
                    flat[f"bootstrap_cis.{metric}.{sub_key}"] = sub_value
        elif not isinstance(value, list):
            flat[key] = value
    metrics_csv = out / "metrics.csv"
    pd.DataFrame(
        [{"metric": k, "value": v} for k, v in flat.items()]
    ).to_csv(metrics_csv, index=False)
    paths["metrics_csv"] = metrics_csv

    for key, filename in (
        ("threshold_table", "thresholds.csv"),
        ("calibration_table", "calibration.csv"),
        ("decision_curve", "decision_curve.csv"),
        ("subgroup_metrics", "subgroup_metrics.csv"),
    ):
        if result.get(key):
            csv_path = out / filename
            pd.DataFrame(result[key]).to_csv(csv_path, index=False)
            paths[key] = csv_path
    return paths
