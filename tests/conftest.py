from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from house_prices import AREAS, NUMBERS


@pytest.fixture
def houses() -> pd.DataFrame:
    """Three hundred invented houses in two zip codes, one north and one south of the centre."""
    rng = np.random.default_rng(0)
    n = 300
    frame = pd.DataFrame({name: rng.uniform(800, 4000, size=n) for name in AREAS})
    for name in NUMBERS:
        frame[name] = rng.integers(0, 5, size=n)
    north = rng.random(n) < 0.5
    frame["zipcode"] = np.where(north, 98103, 98002)
    frame["lat"] = np.where(north, 47.67, 47.31) + rng.normal(0, 0.01, size=n)
    frame["long"] = -122.3 + rng.normal(0, 0.01, size=n)
    return frame
