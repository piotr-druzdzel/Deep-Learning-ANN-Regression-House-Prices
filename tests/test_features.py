from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from house_prices import FEATURES, encoder, location_waves, zip_code_estimate
from house_prices.features import CENTRE, KM_PER_DEGREE, kilometres


def test_kilometres_are_measured_north_and_east_of_the_centre() -> None:
    # Downtown Seattle to downtown Bellevue is about ten kilometres, almost straight east.
    seattle, bellevue = kilometres([[47.606, -122.332], [47.610, -122.201]])

    assert kilometres([CENTRE]).tolist() == [[0.0, 0.0]]
    assert bellevue[1] - seattle[1] == pytest.approx(9.8, abs=0.2)
    assert bellevue[0] - seattle[0] == pytest.approx(0.4, abs=0.1)


def test_waves_repeat_after_one_wavelength_and_differ_within_it() -> None:
    latitude, longitude = CENTRE
    points = [[latitude + km / KM_PER_DEGREE, longitude] for km in (0.0, 5.0, 10.0)]

    start, half, full = location_waves(points, wavelengths=[10.0])

    assert start == pytest.approx([0, 0, 1, 1])  # sine north and east, cosine north and east
    assert full == pytest.approx(start)
    assert half == pytest.approx([0, 0, -1, 1])


def test_the_switches_of_the_encoder_add_and_remove_descriptions_of_the_location(
    houses: pd.DataFrame,
) -> None:
    def width(**switches: bool) -> int:
        table: np.ndarray = encoder(**switches).fit_transform(houses[FEATURES])
        return len(table[0])

    nothing = width(coordinates=False, waves=False, zip_code=False)

    assert width(coordinates=True, waves=False, zip_code=False) == nothing + 2
    assert width(coordinates=False, waves=True, zip_code=False) == nothing + 16
    assert width(coordinates=False, waves=False, zip_code=True) == nothing + 2  # two zip codes
    assert width() == nothing + 20


def test_a_zip_code_never_seen_in_training_does_not_break_the_encoder(houses: pd.DataFrame) -> None:
    fitted = encoder(coordinates=False, waves=False).fit(houses[FEATURES])

    table = fitted.transform(houses[FEATURES].head(1).assign(zipcode=98199))

    assert table[0, -2:].tolist() == [0.0, 0.0]


def test_the_rule_of_thumb_is_the_area_times_the_median_rate_of_the_zip_code() -> None:
    train = pd.DataFrame(
        {
            "zipcode": [98001, 98001, 98001, 98004],
            "sqft_living": [1000, 1000, 1000, 2000],
            "price": [100_000, 200_000, 900_000, 1_200_000],
        }
    )
    houses = pd.DataFrame({"zipcode": [98001, 98004, 98199], "sqft_living": [1500, 1000, 1000]})

    # Rates: 200 in 98001, 600 in 98004, and the median of all four sales, 400, where none is known.
    assert zip_code_estimate(train, houses).tolist() == [300_000, 600_000, 400_000]
