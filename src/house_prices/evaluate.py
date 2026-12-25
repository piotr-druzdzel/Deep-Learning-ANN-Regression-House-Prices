"""How wrong the estimates are: in percent, in dollars, by price band, and model against model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def percentage_errors(price: ArrayLike, estimate: ArrayLike) -> np.ndarray:
    """Error of each estimate as a share of the price paid; positive when it is too high."""
    paid = np.asarray(price, dtype=np.float64)
    if np.any(paid <= 0):
        raise ValueError("prices must be positive")
    errors: np.ndarray = np.asarray(estimate, dtype=np.float64) / paid - 1
    return errors


def error_summary(price: ArrayLike, estimate: ArrayLike) -> dict[str, float]:
    """The error measures used in this study.

    - ``median_ape``, ``mean_ape``: median and mean absolute error in percent of the price.
    - ``within_10``: share of the houses estimated to within 10% of their price.
    - ``mae``: mean absolute error in dollars. ``median_ae``: the median one.
    - ``bias``: median signed error in percent; negative when the estimates are too low.
    - ``rmse_log``: root mean squared error of the log price, which the models minimise.
    - ``r2``: share of the variance of the price (in dollars) that is explained;
      NaN when all prices are the same.
    """
    paid = np.asarray(price, dtype=np.float64)
    estimated = np.asarray(estimate, dtype=np.float64)
    relative = percentage_errors(paid, estimated)
    dollars = np.abs(estimated - paid)
    log_error = np.log(estimated) - np.log(paid)
    variation = np.sum((paid - paid.mean()) ** 2)
    return {
        "median_ape": float(np.median(np.abs(relative))),
        "mean_ape": float(np.mean(np.abs(relative))),
        "within_10": float(np.mean(np.abs(relative) <= 0.10)),
        "mae": float(np.mean(dollars)),
        "median_ae": float(np.median(dollars)),
        "bias": float(np.median(relative)),
        "rmse_log": float(np.sqrt(np.mean(log_error**2))),
        "r2": float(1 - np.sum((estimated - paid) ** 2) / variation) if variation else np.nan,
    }


def errors_by_band(
    price: ArrayLike, estimate: ArrayLike, edges: Sequence[float], by: ArrayLike | None = None
) -> pd.DataFrame:
    """``error_summary`` and the number of houses for each band ``[edge, next edge)``.

    The bands are bands of the price paid, unless ``by`` gives other values to sort by, such as
    the estimate itself. The last band is open at the top. Empty bands are left out.
    """
    paid = np.asarray(price, dtype=np.float64)
    estimated = np.asarray(estimate, dtype=np.float64)
    sort_by = paid if by is None else np.asarray(by, dtype=np.float64)
    band = np.digitize(sort_by, edges) - 1
    if band.min() < 0:
        raise ValueError("the first edge must not be above the lowest value")
    rows = {}
    for number, low in enumerate(edges):
        member = band == number
        if member.any():
            rows[low] = {"n": int(member.sum()), **error_summary(paid[member], estimated[member])}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["n"] = table["n"].astype(int)
    return table


def paired_difference(
    first: ArrayLike, second: ArrayLike, n_resamples: int = 2000, random_state: int = 0
) -> tuple[float, float, float]:
    """Mean of ``first - second`` over the same houses, with a 95% bootstrap interval.

    Houses are resampled, not models: the interval answers whether the lead would hold on
    another sample of sales. It excludes 0 when the lead is more than noise.
    """
    difference = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    if difference.ndim != 1 or difference.size == 0:
        raise ValueError("need two series of the same, non-zero length")
    rng = np.random.default_rng(random_state)
    means = [
        difference[rng.integers(difference.size, size=difference.size)].mean()
        for _ in range(n_resamples)
    ]
    low, high = np.quantile(means, [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)
