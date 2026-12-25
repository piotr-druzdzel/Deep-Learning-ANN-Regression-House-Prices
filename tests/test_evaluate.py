from __future__ import annotations

import numpy as np
import pytest

from house_prices import error_summary, errors_by_band, paired_difference, percentage_errors


def test_percentage_errors_are_positive_when_the_estimate_is_too_high() -> None:
    assert percentage_errors([100, 200], [110, 150]).tolist() == pytest.approx([0.10, -0.25])


def test_a_price_of_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        percentage_errors([0, 200], [110, 150])


def test_the_summary_measures_errors_in_percent_and_in_dollars() -> None:
    summary = error_summary([100, 200, 400], [105, 160, 400])

    assert summary["median_ape"] == pytest.approx(0.05)
    assert summary["mean_ape"] == pytest.approx(0.25 / 3)
    assert summary["within_10"] == pytest.approx(2 / 3)
    assert summary["mae"] == pytest.approx(15)
    assert summary["median_ae"] == pytest.approx(5)
    assert summary["bias"] == pytest.approx(0.0)
    assert summary["rmse_log"] == pytest.approx(np.sqrt((np.log(1.05) ** 2 + np.log(0.8) ** 2) / 3))


def test_r2_is_one_for_perfect_estimates_and_zero_for_the_mean() -> None:
    price = np.array([100.0, 200.0, 600.0])

    assert error_summary(price, price)["r2"] == pytest.approx(1.0)
    assert error_summary(price, np.full(3, 300.0))["r2"] == pytest.approx(0.0)


def test_bands_include_their_lower_edge_and_leave_out_empty_ones() -> None:
    price = [100, 299, 300, 900]
    estimate = [110, 299, 330, 450]

    table = errors_by_band(price, estimate, edges=[0, 300, 500, 800])

    assert table.index.tolist() == [0, 300, 800]
    assert table["n"].tolist() == [2, 1, 1]
    assert table["bias"].tolist() == pytest.approx([0.05, 0.10, -0.50])
    assert np.isnan(table["r2"].tolist()[1])  # a single house has no variance to explain


def test_bands_can_follow_the_estimate_instead_of_the_price() -> None:
    table = errors_by_band([100, 400], [350, 390], edges=[0, 300], by=[350, 390])

    assert table.index.tolist() == [300]
    assert table["n"].tolist() == [2]


def test_values_below_the_first_edge_are_refused() -> None:
    with pytest.raises(ValueError, match="first edge"):
        errors_by_band([100, 400], [100, 400], edges=[200, 300])


def test_a_paired_difference_tells_a_steady_lead_from_noise() -> None:
    rng = np.random.default_rng(0)
    error = rng.exponential(0.1, size=2000)

    steady = paired_difference(error + 0.01, error)
    noise = paired_difference(error, rng.permutation(error))

    assert steady == pytest.approx((0.01, 0.01, 0.01))
    assert noise[1] < 0 < noise[2]


def test_a_paired_difference_needs_the_same_houses() -> None:
    with pytest.raises(ValueError):
        paired_difference([0.1, 0.2, 0.3], [0.1, 0.2])
    with pytest.raises(ValueError, match="non-zero"):
        paired_difference([], [])
