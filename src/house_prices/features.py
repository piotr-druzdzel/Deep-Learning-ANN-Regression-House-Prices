"""What the models are told about a house: its size, its quality, and above all where it stands."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

AREAS = ["sqft_living", "sqft_lot", "sqft_above", "sqft_living15", "sqft_lot15"]
NUMBERS = [
    "bedrooms",
    "bathrooms",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_basement",
    "yr_built",
    "last_work",
]
COORDINATES = ["lat", "long"]
ZIP_CODE = "zipcode"
FEATURES = [*AREAS, *NUMBERS, *COORDINATES, ZIP_CODE]

CENTRE = (47.55, -122.20)  # the middle of the populated part of the county
KM_PER_DEGREE = 111.2
WAVELENGTHS_KM = (40.0, 20.0, 10.0, 5.0)


def kilometres(coordinates: ArrayLike) -> np.ndarray:
    """Latitude and longitude as kilometres north and east of ``CENTRE``.

    The county is small enough to treat it as flat.
    """
    degrees = np.asarray(coordinates, dtype=np.float64)
    north = (degrees[:, 0] - CENTRE[0]) * KM_PER_DEGREE
    east = (degrees[:, 1] - CENTRE[1]) * KM_PER_DEGREE * np.cos(np.radians(CENTRE[0]))
    return np.column_stack([north, east])


def location_waves(
    coordinates: ArrayLike, wavelengths: Sequence[float] = WAVELENGTHS_KM
) -> np.ndarray:
    """Sine and cosine of the position, north and east, at several wavelengths in kilometres.

    A dense network is slow to learn a function that changes sharply over a short distance, and
    prices do: a lake shore or a district border is enough. Waves of 40 down to 5 kilometres
    (Fourier features) hand it the short distances directly.
    """
    position = kilometres(coordinates)
    waves = [
        wave(2 * np.pi * position / length) for length in wavelengths for wave in (np.sin, np.cos)
    ]
    return np.hstack(waves)


def encoder(
    *, coordinates: bool = True, waves: bool = True, zip_code: bool = True
) -> ColumnTransformer:
    """Turn sales into the table of numbers the ridge regression and the network are fitted on.

    Areas are log-scaled because their effect on a price is roughly proportional; all numbers
    are standardised; the zip code becomes one column per area. The three switches leave out
    ways of describing the location, to measure what each is worth.
    """
    parts = [
        ("areas", make_pipeline(FunctionTransformer(np.log), StandardScaler()), AREAS),
        ("numbers", StandardScaler(), NUMBERS),
    ]
    if coordinates:
        parts.append(("coordinates", StandardScaler(), COORDINATES))
    if waves:
        parts.append(("waves", FunctionTransformer(location_waves), COORDINATES))
    if zip_code:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts.append(("zip", one_hot, [ZIP_CODE]))
    return ColumnTransformer(parts)


def zip_code_estimate(train: pd.DataFrame, houses: pd.DataFrame) -> np.ndarray:
    """The rule of thumb: living area times the median price per square foot of the zip code.

    A zip code without a sale in ``train`` gets the median of all sales.
    """
    per_sqft = train["price"] / train["sqft_living"]
    by_zip = per_sqft.groupby(train[ZIP_CODE]).median()
    rate = houses[ZIP_CODE].map(by_zip).fillna(per_sqft.median())
    return (rate * houses["sqft_living"]).to_numpy(dtype=np.float64)
