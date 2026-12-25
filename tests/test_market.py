from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from house_prices import at_last_level, monthly_price_level


def sales_in_a_rising_market() -> tuple[np.ndarray, pd.Series, pd.Series]:
    rng = np.random.default_rng(0)
    months = np.repeat([0, 1, 2], 400)
    # Later months sell smaller houses, so the average price falls while the level rises.
    size = rng.normal(loc=-0.5 * months, scale=1.0)
    log_price = 13 + 0.4 * size + np.array([0.0, 0.02, 0.05])[months]
    dates = pd.Series(pd.Timestamp("2015-01-15") + pd.to_timedelta(months * 30, unit="D"))
    return size.reshape(-1, 1), pd.Series(log_price), dates


def test_the_level_is_free_of_the_mix_of_houses_sold() -> None:
    houses, log_price, dates = sales_in_a_rising_market()

    level = monthly_price_level(houses, log_price, dates)

    by_month = log_price.groupby(dates.dt.month).mean()
    assert by_month.iloc[-1] < by_month.iloc[0]  # the plain average points the wrong way
    assert [str(period) for period in level.index] == ["2015-01", "2015-02", "2015-03"]
    assert level.tolist() == pytest.approx([-0.05, -0.03, 0.0])


def test_the_level_does_not_need_independent_columns() -> None:
    # One column per zip code always adds up to 1, exactly like the columns of the months.
    houses, log_price, dates = sales_in_a_rising_market()
    in_first = np.arange(len(houses)) % 2 == 0
    one_hot = np.column_stack([in_first, ~in_first]).astype(float)

    level = monthly_price_level(np.hstack([houses, one_hot]), log_price, dates)

    assert level.tolist() == pytest.approx([-0.05, -0.03, 0.0])


def test_past_prices_are_raised_to_the_level_of_the_last_month() -> None:
    houses, log_price, dates = sales_in_a_rising_market()
    level = monthly_price_level(houses, log_price, dates)

    adjusted = at_last_level(log_price, dates, level)

    january, march = dates.dt.month == 1, dates.dt.month == 3
    assert (adjusted - log_price)[january].to_numpy() == pytest.approx(0.05)
    assert (adjusted - log_price)[march].to_numpy() == pytest.approx(0.0)
