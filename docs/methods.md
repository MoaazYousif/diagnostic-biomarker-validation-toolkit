# Methods and interpretation

This document defines every quantity the toolkit reports, the assumptions
behind it, and how it should — and should not — be interpreted.

## Why AUC alone is insufficient

ROC AUC measures ranking: the probability that a randomly chosen positive
case scores above a randomly chosen negative case. It is threshold-free,
prevalence-free and calibration-free. Those are exactly the dimensions on
which diagnostic tests succeed or fail in practice:

- A triage or screening pathway lives at **one operating point**. Sensitivity
  at 95% specificity can be poor while AUC looks respectable.
- **Predictive values depend on prevalence.** Performance in an enriched
  case-control study does not transfer to a low-prevalence population.
- **Probabilities must mean what they say.** A miscalibrated model misleads
  every downstream decision that uses its risk estimates.
- **Clinical utility is a trade-off.** Decision-curve analysis weighs true
  positives against false positives at the threshold probability where a
  clinician would act.

The toolkit therefore never reports AUC in isolation.

## Definitions

### Discrimination

- **ROC AUC** and **average precision** (area under the precision–recall
  curve, step-wise) via scikit-learn. Average precision should be read
  against the no-skill baseline equal to the observed prevalence.

### Operating points

A case is predicted positive when `y_score >= threshold`.

- **Sensitivity at fixed specificity** (90%, 95%): among thresholds whose
  specificity meets the target, the maximum sensitivity, reported with the
  achieved specificity and threshold. If no observed threshold meets the
  target, sensitivity is 0 at specificity 1 (the trivial
  predict-nobody-positive rule).
- **Specificity at fixed sensitivity** (90%): symmetric definition.

These are *best achievable on this evaluation set* values. Selecting an
operating point on the same data used to evaluate it is optimistic; the
chosen point needs confirmation on independent data.

### Threshold table

Sensitivity, specificity, PPV, NPV, accuracy and F1 at thresholds
0.10–0.90, plus PPV/NPV adjusted to the target prevalence (below).

### Prevalence-adjusted predictive values

For sensitivity Se, specificity Sp and target prevalence π:

- PPV = Se·π / (Se·π + (1 − Sp)(1 − π))
- NPV = Sp·(1 − π) / (Sp·(1 − π) + (1 − Se)π)

Assumption: sensitivity and specificity transport to the target population.
Spectrum differences (stage mix, comorbidity, referral filters) can violate
this, which is one more reason external validation in the intended-use
population is required.

### Calibration

Ten equal-width bins over [0, 1]. Each bin reports its count, mean predicted
probability and observed event rate. **ECE** is the count-weighted mean
absolute difference between mean predicted and observed rate. **Brier score**
is the mean squared error of the predicted probabilities; it mixes
calibration and discrimination, so read it alongside the calibration plot.
Calibration is only meaningful when `y_score` is a genuine probability.

### Decision-curve analysis

Net benefit at threshold probability p<sub>t</sub>:

    NB = TP/n − (FP/n) · p_t / (1 − p_t)

compared against treat-all and treat-none strategies over
p<sub>t</sub> ∈ [0.01, 0.50] (Vickers & Elkin, *Med Decis Making* 2006).
The model is clinically useful at p<sub>t</sub> only where its net benefit
exceeds both default strategies. The relevant p<sub>t</sub> range is a
clinical judgement about the harm/benefit trade-off of acting on a positive
result; the toolkit does not choose it for you.

### Bootstrap confidence intervals

Stratified resampling within each class (preserving evaluation-set
prevalence), percentile intervals, default 1,000 resamples, fixed seed for
exact reproducibility. Intervals quantify sampling uncertainty on this
evaluation set only — they do not capture spectrum shift, assay drift or
other transportability failures.

### Subgroups

Per-subgroup n, positives, prevalence, ROC AUC, average precision and Brier
score. Single-class subgroups report AUC as not estimable rather than
inventing a number. Small subgroups produce unstable estimates; report the
counts alongside any claim.

## What this toolkit does not do

- It does not train models, select features or tune thresholds.
- It does not replace external or prospective validation.
- It does not assess fairness beyond the subgroup summaries you request.
- It is not a clinical device and must not inform patient care.
