"""Synthetic example data.

The generated dataset is **simulated for software demonstration only**.  It
is not clinical data, is not derived from any patient cohort, and must not
be used to draw conclusions about any real biomarker or model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["make_synthetic_example"]


def make_synthetic_example(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate a clearly-labelled synthetic evaluation set.

    Each simulated individual is assigned a true event probability drawn
    from a Beta(1, 3) distribution (mean prevalence 0.25), the outcome is
    drawn from that probability, and the probability itself is reported as
    ``y_score``.  The example therefore has moderate, imperfect
    discrimination and approximately correct calibration by construction —
    a realistic setting in which to interrogate operating points,
    predictive values and net benefit.  A synthetic ``subgroup`` column
    illustrates subgroup reporting; it does not correspond to any real
    site or population.
    """
    if n < 20:
        raise ValueError("n must be at least 20 for a meaningful example.")
    rng = np.random.default_rng(seed)
    y_score = rng.beta(1.0, 3.0, size=n)
    y_true = (rng.random(n) < y_score).astype(int)
    # Guarantee both classes regardless of seed / n.
    if y_true.sum() == 0:
        y_true[0] = 1
    if y_true.sum() == n:
        y_true[0] = 0
    subgroup = rng.choice(["synthetic_site_a", "synthetic_site_b"], size=n)
    return pd.DataFrame(
        {
            "y_true": y_true,
            "y_score": np.round(y_score, 6),
            "subgroup": subgroup,
            "data_source": "SYNTHETIC_EXAMPLE_NOT_CLINICAL_DATA",
        }
    )
