"""Projected series -> walk-forward token index arrays."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from symbolic_ts.binning import SigmaBinner
from symbolic_ts.splits import walk_forward_split
from symbolic_ts.vocabulary import NEUTRAL_CHANGE_LABELS, NEUTRAL_VOLATILITY_LABELS

ALL_TOKENS = tuple(f"{c}_{v}" for c in NEUTRAL_CHANGE_LABELS for v in NEUTRAL_VOLATILITY_LABELS)
N_TOKENS = len(ALL_TOKENS)
_TOKEN_TO_INDEX = {token: index for index, token in enumerate(ALL_TOKENS)}


@dataclass(frozen=True)
class FoldTokens:
    """One series in one fold: tokens up to the end of the validation block."""

    tokens: np.ndarray
    train_end: int
    validation_start: int

    @property
    def train(self) -> np.ndarray:
        return self.tokens[: self.train_end]


@dataclass(frozen=True)
class FoldTokenizer:
    """Fits sigma on each fold's training positions only, so that no
    validation value influences the symbols."""

    n_folds: int
    context_len: int

    def tokenize(self, projected: pd.DataFrame) -> list[FoldTokens]:
        folds = walk_forward_split(projected, n_folds=self.n_folds, context_len=self.context_len)
        return [self._tokenize_fold(projected, fold.train_indices, fold.validation_indices) for fold in folds]

    @staticmethod
    def _tokenize_fold(projected: pd.DataFrame, train: np.ndarray, validation: np.ndarray) -> FoldTokens:
        train_rows = projected.iloc[train]
        change = SigmaBinner(labels=NEUTRAL_CHANGE_LABELS).fit(train_rows["change"])
        volatility = SigmaBinner(labels=NEUTRAL_VOLATILITY_LABELS, log_scale=True).fit(train_rows["volatility"])
        span = projected.iloc[: int(validation.max()) + 1]
        labels = zip(change.transform(span["change"]), volatility.transform(span["volatility"]), strict=True)
        return FoldTokens(
            tokens=np.array([_TOKEN_TO_INDEX[f"{c}_{v}"] for c, v in labels], dtype=np.int64),
            train_end=int(train.max()) + 1,
            validation_start=int(validation.min()),
        )
