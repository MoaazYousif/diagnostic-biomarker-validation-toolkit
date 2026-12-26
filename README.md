# Diagnostic Biomarker Validation Toolkit

**AUC alone is not validation.** A model can rank cases well and still be
useless — or harmful — at every threshold a clinician could actually use: it
may detect almost no early-stage disease at a specificity a screening or
triage pathway can tolerate, its predicted probabilities may be badly
miscalibrated, and its positive predictive value may collapse once it leaves
an enriched case-control cohort for a real population with low prevalence.

This toolkit evaluates a diagnostic biomarker panel or risk score the way it
would need to be evaluated before any clinical claim is defensible. Given
true labels and predicted probabilities on an evaluation set, it reports, in
one reproducible run:

- **Discrimination** — ROC AUC and average precision (PR AUC)
- **Operating points that matter** — sensitivity at fixed 90% and 95%
  specificity, and specificity at fixed 90% sensitivity, with the thresholds
  that achieve them
- **Threshold table** — sensitivity, specificity, PPV, NPV, accuracy and F1
  across thresholds
- **Calibration** — calibration bins, expected calibration error (ECE) and
  Brier score
- **Decision-curve analysis** — net benefit across threshold probabilities,
  against treat-all and treat-none strategies
- **Prevalence-adjusted PPV/NPV** — predictive values transported by Bayes'
  rule to a target-population prevalence you state explicitly, instead of
  silently inheriting the evaluation cohort's prevalence
- **Bootstrap 95% confidence intervals** — stratified, seeded and
  reproducible, for AUC and the key operating-point metrics
- **Subgroup performance** — per-subgroup discrimination, so a headline
  number cannot hide a subgroup where the model fails

Outputs are machine-readable (JSON/CSV), publication-ready (SVG figures with
real text, not raster images) and human-readable (a single self-contained
HTML report).

> **Scope and honesty note.** This is research software, not a clinical
> device. Metrics computed here describe performance **on the evaluation set
> you supply only**. They do not establish clinical validity: independent
> external validation, and ideally prospective evaluation in the
> intended-use population, are still required. Operating points selected on
> the same data used to evaluate them are optimistic. The bundled example
> data are **synthetic** — simulated for demonstration, not clinical data and
> not derived from any patient cohort.

## Installation

```bash
git clone https://github.com/MoaazYousif/diagnostic-biomarker-validation-toolkit.git
cd diagnostic-biomarker-validation-toolkit
pip install -e .            # core package + CLI
pip install -e ".[app]"     # additionally install Streamlit for the web app
```

Requires Python ≥ 3.10. Core dependencies: pandas, NumPy, scikit-learn,
Matplotlib.

## Quickstart

### Command line

```bash
# 1. Generate the clearly-labelled synthetic example (simulated data)
dbv-validate --generate-example examples/synthetic_example.csv

# 2. Validate it, adjusting predictive values to a 5% prevalence population
dbv-validate examples/synthetic_example.csv \
    --outdir results \
    --prevalence 0.05 \
    --bootstrap 1000 \
    --subgroup subgroup
```

### Python

```python
import pandas as pd
from diagnostic_biomarker_validation import evaluate, make_synthetic_example

frame = make_synthetic_example()          # SYNTHETIC demo data
result = evaluate(frame, prevalence=0.05, n_bootstrap=1000, seed=42,
                  subgroup_col="subgroup")
print(result["roc_auc"])
print(result["sensitivity_at_95_specificity"])
```

### Streamlit app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV or explore the synthetic example interactively, adjust the
target prevalence, and download the metrics JSON and HTML report.

## Input schema

A CSV with one row per evaluated individual:

| Column     | Required | Description                                              |
|------------|----------|----------------------------------------------------------|
| `y_true`   | yes      | True outcome, binary coded `0` / `1`; both classes must be present |
| `y_score`  | yes      | Predicted probability in [0, 1]; higher = more likely positive |
| `subgroup` | no       | Any grouping column (site, sex, stage, …) named via `--subgroup` |

Extra columns are ignored. Invalid inputs — missing columns, non-binary or
missing labels, missing/non-numeric/infinite scores, a single class — fail
with a clear error rather than producing silent nonsense. Scores outside
[0, 1] are accepted for discrimination and threshold analyses, but
calibration, Brier score and decision-curve analysis require probabilities
and are then reported as unavailable, with an explanatory note.

## Outputs

Running the CLI writes to `--outdir` (default `results/`):

| File                            | Contents                                            |
|---------------------------------|-----------------------------------------------------|
| `metrics.json`                  | Complete results, including tables and bootstrap CIs |
| `metrics.csv`                   | Flat metric/value table                              |
| `thresholds.csv`                | Threshold table incl. prevalence-adjusted PPV/NPV    |
| `calibration.csv`               | Calibration bins (count, mean predicted, observed)   |
| `decision_curve.csv`            | Net benefit by threshold probability                 |
| `subgroup_metrics.csv`          | Per-subgroup metrics (only with `--subgroup`)        |
| `figures/roc_curve.svg`         | ROC curve with 90%/95%-specificity operating points  |
| `figures/precision_recall_curve.svg` | Precision–recall curve vs. prevalence baseline  |
| `figures/calibration_curve.svg` | Calibration plot with bin counts                     |
| `figures/decision_curve.svg`    | Decision curve vs. treat-all / treat-none            |
| `report.html`                   | Self-contained report with embedded figures and caveats |

## Methods in brief

- **Sensitivity at fixed specificity** (and vice versa): among thresholds
  meeting the constraint, the best achievable value is reported together with
  the achieved companion metric and threshold — never the target alone.
- **Prevalence adjustment:** PPV = Se·π / [Se·π + (1−Sp)(1−π)] and
  NPV = Sp·(1−π) / [Sp·(1−π) + (1−Se)π] at stated prevalence π. A test with
  80% sensitivity and 90% specificity has PPV ≈ 47% at 10% prevalence but
  only ≈ 7.5% at 1% prevalence; this toolkit makes that impossible to miss.
- **Calibration:** ten equal-width probability bins; ECE is the
  count-weighted mean absolute gap between mean predicted probability and
  observed event rate. Brier score is the mean squared probability error.
- **Decision-curve analysis:** net benefit = TP/n − (FP/n)·[p<sub>t</sub>/(1−p<sub>t</sub>)]
  across threshold probabilities p<sub>t</sub> from 0.01 to 0.50
  (Vickers & Elkin, 2006).
- **Uncertainty:** stratified (within-class) bootstrap percentile intervals,
  preserving evaluation-set prevalence, with a fixed default seed (42) so
  every reported interval is exactly reproducible.

See [`docs/methods.md`](docs/methods.md) for definitions, assumptions and
interpretation guidance.

## Interpretation caveats

1. **Evaluation-set performance is not clinical validity.** External
   validation on independent data — ideally prospective, in the intended-use
   population and setting — remains necessary.
2. **Do not tune on the test set.** Thresholds or operating points chosen
   because they look best in this report are optimistically biased; prespecify
   them, or validate the chosen point on fresh data.
3. **Predictive values belong to a prevalence.** Always state the prevalence
   a PPV/NPV refers to, and check whether it matches your target population.
4. **Small subgroups give noisy estimates.** Subgroup AUCs from few positives
   should be read with their sample sizes, not as verdicts.
5. **Not a clinical device.** Nothing here should inform patient care.

## Development

```bash
pip install -e ".[test]"
python -m pytest -q
```

Tests cover hand-checkable metric values, prevalence adjustment,
decision-curve arithmetic, input validation, bootstrap reproducibility and a
CLI smoke test. CI runs the suite on Python 3.10–3.12.

## Citation

If you use this toolkit in your work, please cite it (see
[`CITATION.cff`](CITATION.cff)):

> Saadaldin, M. M. (2026). *Diagnostic Biomarker Validation Toolkit*
> (Version 0.1.0) [Software]. https://github.com/MoaazYousif/diagnostic-biomarker-validation-toolkit

## Author

**Moaaz M. Saadaldin** — bioinformatics researcher working on computational
discovery and validation of molecular biomarkers for early detection of
high-grade serous ovarian cancer.
ORCID: [0000-0002-0491-661X](https://orcid.org/0000-0002-0491-661X)

## License

MIT — see [`LICENSE`](LICENSE).
