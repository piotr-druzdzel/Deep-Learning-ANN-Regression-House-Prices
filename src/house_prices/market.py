"""How the price level moved from month to month, for comparable houses."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def monthly_price_level(houses: np.ndarray, log_price: ArrayLike, dates: pd.Series) -> pd.Series:
    """Log price level of every month relative to the last one, which is 0.

    A least-squares fit of the log price on the features of the houses plus one column per
    month (a hedonic price index). The month effects say what a month added to the price of a
    comparable house; the median price of a month also moves with the mix of houses sold.
    """
    months = dates.dt.to_period("M")
    dummies = pd.get_dummies(months, dtype=float)
    design = np.hstack([houses, dummies.to_numpy()])
    coefficients, *_ = np.linalg.lstsq(design, np.asarray(log_price, dtype=np.float64), rcond=None)
    level = coefficients[-dummies.shape[1] :]
    return pd.Series(level - level[-1], index=dummies.columns, name="level")


def at_last_level(log_price: pd.Series, dates: pd.Series, level: pd.Series) -> pd.Series:
    """The log prices as if every sale had taken place in the last month of ``level``."""
    adjusted: pd.Series = log_price - dates.dt.to_period("M").map(level).astype(float)
    return adjusted
