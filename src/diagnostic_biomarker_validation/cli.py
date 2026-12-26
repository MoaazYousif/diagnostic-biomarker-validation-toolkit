"""Command-line interface.

Examples
--------
Generate the synthetic example and validate it::

    dbv-validate --generate-example examples/synthetic_example.csv
    dbv-validate examples/synthetic_example.csv --outdir results \
        --prevalence 0.05 --subgroup subgroup
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .core import InputValidationError, evaluate, validate_inputs
from .data import make_synthetic_example
from .figures import make_figures
from .report import write_html_report, write_outputs

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dbv-validate",
        description=(
            "Honest validation of a diagnostic biomarker / risk score: "
            "discrimination, operating points, calibration, decision-curve "
            "net benefit and prevalence-adjusted predictive values."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="CSV with columns y_true (0/1) and y_score (predicted probability).",
    )
    parser.add_argument(
        "--outdir", default="results",
        help="Output directory (default: results).",
    )
    parser.add_argument(
        "--prevalence", type=float, default=None,
        help="Target-population prevalence for adjusted PPV/NPV "
             "(default: prevalence observed in the evaluation set).",
    )
    parser.add_argument(
        "--bootstrap", type=int, default=1000,
        help="Bootstrap resamples for 95%% CIs; 0 disables (default: 1000).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible bootstrap intervals (default: 42).",
    )
    parser.add_argument(
        "--subgroup", default=None,
        help="Optional column name for per-subgroup performance reporting.",
    )
    parser.add_argument(
        "--generate-example", metavar="PATH", default=None,
        help="Write the clearly-labelled synthetic example CSV to PATH and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.generate_example:
        path = Path(args.generate_example)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_synthetic_example(seed=args.seed).to_csv(path, index=False)
        print(f"Wrote SYNTHETIC example data (not clinical data) to {path}")
        return 0

    if not args.input:
        build_parser().print_usage(sys.stderr)
        print("error: an input CSV is required (or use --generate-example)",
              file=sys.stderr)
        return 2
    if args.prevalence is not None and not 0.0 < args.prevalence < 1.0:
        print("error: --prevalence must be strictly between 0 and 1",
              file=sys.stderr)
        return 2
    if args.bootstrap < 0 or (0 < args.bootstrap < 10):
        print("error: --bootstrap must be 0 or at least 10", file=sys.stderr)
        return 2

    try:
        raw = pd.read_csv(args.input)
        data = validate_inputs(raw, subgroup_col=args.subgroup)
        result = evaluate(
            data,
            prevalence=args.prevalence,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            subgroup_col=args.subgroup,
        )
    except FileNotFoundError:
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    except (InputValidationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    outdir = Path(args.outdir)
    paths = write_outputs(result, outdir)
    figures = make_figures(
        data["y_true"].to_numpy(dtype=int),
        data["y_score"].to_numpy(dtype=float),
        result,
        outdir / "figures",
    )
    report_path = write_html_report(result, figures, outdir / "report.html")

    sens90 = result["sensitivity_at_90_specificity"]["sensitivity"]
    print(f"n = {result['n']}  positives = {result['n_positive']}  "
          f"observed prevalence = {result['observed_prevalence']:.3f}")
    print(f"ROC AUC = {result['roc_auc']:.3f}   "
          f"average precision = {result['average_precision']:.3f}")
    print(f"Sensitivity at 90% specificity = {sens90:.3f}")
    if result["brier_score"] is not None:
        print(f"Brier score = {result['brier_score']:.3f}   "
              f"ECE = {result['expected_calibration_error']:.3f}")
    for note in result["notes"]:
        print(f"note: {note}")
    print(f"Wrote {paths['metrics_json']}, {report_path} and "
          f"{len(figures)} SVG figure(s) under {outdir}/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
