#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import abc

import numpy as np

from timef.schema import Recording


def channel_variance(values: np.ndarray) -> np.ndarray:
    """Variance of each channel of a (channels, time) array over its non-missing values (0 if none)."""
    variances = np.zeros(values.shape[0], dtype=np.float32)
    for idx, channel in enumerate(values):
        valid = channel[np.isfinite(channel)]
        if valid.size > 0:
            variances[idx] = float(np.var(valid))
    return variances


def channel_has_data(values: np.ndarray) -> np.ndarray:
    """Whether each channel of a (channels, time) array has at least one non-NaN value."""
    return ~np.isnan(values).all(axis=1)


class Transformer(abc.ABC):
    @abc.abstractmethod
    def transform_row(self, row: dict) -> Recording: ...
