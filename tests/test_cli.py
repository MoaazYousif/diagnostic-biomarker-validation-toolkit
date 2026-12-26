"""CLI smoke tests: example generation, full run, and error handling."""

import json

import pandas as pd

from diagnostic_biomarker_validation.cli import main


def test_generate_example_then_validate(tmp_path, capsys):
    example = tmp_path / "synthetic_example.csv"
    assert main(["--generate-example", str(example)]) == 0
    frame = pd.read_csv(example)
    assert set(frame["data_source"]) == {"SYNTHETIC_EXAMPLE_NOT_CLINICAL_DATA"}

    outdir = tmp_path / "results"
    exit_code = main(
        [
            str(example),
            "--outdir", str(outdir),
            "--prevalence", "0.05",
            "--bootstrap", "50",
            "--subgroup", "subgroup",
        ]
    )
    assert exit_code == 0
    for name in ("metrics.json", "metrics.csv", "thresholds.csv",
                 "calibration.csv", "decision_curve.csv",
                 "subgroup_metrics.csv", "report.html"):
        assert (outdir / name).is_file(), name
    figures = sorted((outdir / "figures").glob("*.svg"))
    assert {f.name for f in figures} == {
        "roc_curve.svg",
        "precision_recall_curve.svg",
        "calibration_curve.svg",
        "decision_curve.svg",
    }
    # Figures are text SVG, not binary rasters.
    assert figures[0].read_text(encoding="utf-8").lstrip().startswith("<?xml")

    metrics = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n"] == len(frame)
    assert 0.5 < metrics["roc_auc"] < 1.0
    report = (outdir / "report.html").read_text(encoding="utf-8")
    assert "not a clinical device" in report
    assert "external" in report.lower()
    assert "ROC AUC" in capsys.readouterr().out


def test_cli_rejects_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "nope.csv")]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_rejects_bad_schema(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"label": [0, 1], "score": [0.2, 0.9]}).to_csv(bad, index=False)
    assert main([str(bad), "--outdir", str(tmp_path / "out")]) == 2
    assert "Missing required column" in capsys.readouterr().err


def test_cli_rejects_bad_prevalence(tmp_path, capsys):
    example = tmp_path / "example.csv"
    assert main(["--generate-example", str(example)]) == 0
    assert main([str(example), "--prevalence", "1.5"]) == 2
    assert "prevalence" in capsys.readouterr().err
