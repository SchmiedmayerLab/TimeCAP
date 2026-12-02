#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass
class DetectionResult:
    event_type: Literal["trend", "spike", "spike_multi"]
    start_minute: int | None = None
    end_minute: int | None = None
    direction: Literal["increasing", "decreasing"] | None = None
    spike_minutes: list[int] | None = None
    score: float = 0.0

    def __post_init__(self) -> None:
        if self.event_type == "trend":
            if self.start_minute is None or self.end_minute is None or self.direction is None:
                raise ValueError("trend requires start_minute, end_minute, and direction")
        elif not self.spike_minutes:
            raise ValueError(f"{self.event_type} requires spike_minutes")

    # ``start_minute``/``end_minute`` and ``spike_minutes`` are sample indices
    # as the detectors find them, so ``end_minute`` is the last sample of the
    # trend (inclusive). ``window`` converts them to the ``Annotation.window``
    # convention (half-open, see ``timef.schema.Annotation``).

    def template_vars(self) -> dict:
        if self.event_type == "trend":
            # Render end as the half-open exclusive boundary so a single-unit
            # window reads "from 32 to 33" instead of "from 32 to 32".
            start, end = self.window
            return {"direction": self.direction, "start": start, "end": end}
        return {"times": _format_times(self.spike_minutes)}

    @property
    def window(self) -> tuple[int, int]:
        """Half-open ``(start, end)`` span with ``end`` exclusive.

        A single spike is an instant, not a span, so it stays an explicit point
        ``(s, s)``. Consumers can tell it apart because a half-open window with
        ``start == end`` would otherwise be empty.
        """
        if self.event_type == "trend":
            return (self.start_minute, self.end_minute + 1)
        if len(self.spike_minutes) == 1:
            minute = self.spike_minutes[0]
            return (minute, minute)
        return (min(self.spike_minutes), max(self.spike_minutes) + 1)


def _format_times(minutes: list[int]) -> str:
    if len(minutes) == 1:
        return str(minutes[0])
    if len(minutes) == 2:
        return f"{minutes[0]} and {minutes[1]}"
    return ", ".join(str(m) for m in minutes[:-1]) + f", and {minutes[-1]}"


class StructuralDetector(abc.ABC):
    def __init__(self, filter_zeros: bool = False):
        self.filter_zeros = filter_zeros

    def detect(self, raw_signal: np.ndarray) -> list[DetectionResult]:
        mask = ~np.isnan(raw_signal)
        if self.filter_zeros:
            mask &= raw_signal != 0
        indices = np.where(mask)[0].astype(np.int32)
        filtered_signal = raw_signal[indices].astype(float)
        if len(filtered_signal) == 0:
            return []
        return self._detect(filtered_signal, indices)

    @abc.abstractmethod
    def _detect(self, filtered_signal: np.ndarray, indices: np.ndarray) -> list[DetectionResult]: ...
