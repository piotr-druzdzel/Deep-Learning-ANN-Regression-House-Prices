"""The neural network: a small dense network in PyTorch that predicts the logarithm of a price.

It is a scikit-learn estimator, so it goes through the same pipelines and splits as the other
models. The recipe is deliberately plain: a fixed number of epochs with a learning rate that
falls to zero along a cosine. Nothing is stopped early, so no data have to be set aside for that.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn


class DenseNetwork(nn.Module):
    """Dense layers with SiLU and dropout, and one output."""

    def __init__(self, inputs: int, hidden: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = inputs
        for units in hidden:
            layers += [nn.Linear(width, units), nn.SiLU(), nn.Dropout(dropout)]
            width = units
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.layers(features).squeeze(1)
        return output


class NetworkRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """A dense network trained with AdamW on the squared error of the standardised target.

    ``seed`` decides the first weights, the dropout and the order of the batches: two fits with
    the same seed give the same network. If ``validation`` is given to ``fit``, the error on it
    is recorded after every epoch in ``history_``. It never influences the training.
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
        epochs: int = 40,
        batch_size: int = 128,
        learning_rate: float = 3e-3,
        weight_decay: float = 1e-2,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        validation: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> Self:
        torch.set_num_threads(1)  # a small network: one thread is fastest, and repeatable
        torch.manual_seed(self.seed)
        order = torch.Generator().manual_seed(self.seed)
        target = np.asarray(y, dtype=np.float64)
        self.mean_, self.scale_ = float(target.mean()), float(target.std())
        features = _tensor(X)
        labels = _tensor((target - self.mean_) / self.scale_)

        self.network_ = DenseNetwork(features.shape[1], self.hidden, self.dropout)
        optimiser = torch.optim.AdamW(
            self.network_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        steps = self.epochs * -(-len(features) // self.batch_size)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)
        loss_of = nn.MSELoss()

        rows = []
        for epoch in range(1, self.epochs + 1):
            self.network_.train()
            for batch in torch.randperm(len(features), generator=order).split(self.batch_size):
                loss = loss_of(self.network_(features[batch]), labels[batch])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
            if validation is not None:
                rows.append(
                    {
                        "epoch": epoch,
                        "training": _rmse(target, self.predict(X)),
                        "validation": _rmse(validation[1], self.predict(validation[0])),
                    }
                )
        self.history_ = pd.DataFrame(rows)
        return self

    @torch.no_grad()
    def predict(self, X: ArrayLike) -> np.ndarray:
        self.network_.eval()
        output = self.network_(_tensor(X)).numpy().astype(np.float64)
        prediction: np.ndarray = output * self.scale_ + self.mean_
        return prediction


def _tensor(values: ArrayLike) -> torch.Tensor:
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


def _rmse(actual: ArrayLike, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual, dtype=np.float64) - predicted) ** 2)))
