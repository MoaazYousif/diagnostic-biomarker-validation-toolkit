#!/usr/bin/env python3
"""Regenerate examples/synthetic_example.csv (SYNTHETIC data, not clinical)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic_biomarker_validation import make_synthetic_example  # noqa: E402

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "examples" / "synthetic_example.csv"
    make_synthetic_example(seed=42).to_csv(target, index=False)
    print(f"Wrote SYNTHETIC example data (not clinical data) to {target}")
