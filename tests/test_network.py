from __future__ import annotations

import numpy as np
import pytest

from house_prices import NetworkRegressor


def quick(seed: int = 0, dropout: float = 0.0) -> NetworkRegressor:
    return NetworkRegressor(hidden=(64, 64), dropout=dropout, epochs=30, batch_size=32, seed=seed)


def curve(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.random.default_rng(seed).uniform(-2, 2, size=(n, 2))
    return x, 13 + 0.5 * np.sin(2 * x[:, 0]) * x[:, 1]


def test_the_network_learns_a_relation_that_a_straight_line_cannot_follow() -> None:
    x, y = curve(1000, seed=0)
    x_new, y_new = curve(300, seed=1)

    predicted = quick().fit(x, y).predict(x_new)

    assert predicted.shape == (300,)
    assert np.mean((predicted - y_new) ** 2) < 0.05 * y_new.var()


def test_the_seed_decides_the_result() -> None:
    x, y = curve(200, seed=0)

    first, again, other = (quick(seed).fit(x, y).predict(x) for seed in (0, 0, 1))

    assert np.array_equal(first, again)
    assert not np.allclose(first, other)


def test_watching_the_validation_error_does_not_change_the_training() -> None:
    x, y = curve(200, seed=0)

    plain = quick(dropout=0.2).fit(x, y)
    watched = quick(dropout=0.2).fit(x, y, validation=curve(50, seed=1))

    assert np.array_equal(plain.predict(x), watched.predict(x))
    assert plain.history_.empty
    assert watched.history_["epoch"].tolist() == list(range(1, 31))
    assert watched.history_["training"].iloc[-1] == pytest.approx(
        np.sqrt(np.mean((watched.predict(x) - y) ** 2))
    )


def test_the_output_does_not_depend_on_the_scale_of_the_target() -> None:
    x, y = curve(200, seed=0)

    small = quick().fit(x, y).predict(x)
    large = quick().fit(x, 1000 * y).predict(x)

    assert large == pytest.approx(1000 * small, rel=1e-4)
