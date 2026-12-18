#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Detectors for captioning any TimeNet dataset, built on TimeCap's own.

- ``RobustSpikeDetector`` finds spikes in robust standard deviations of the
  window (median and MAD), so one setting works whatever the signal's unit
  and level. The generic profile uses it.
- ``StepScaled`` makes a detector name positions in the grid's unit when one
  grid sample spans several units (a grid of ``10 milliseconds`` says
  "millisecond 4350", not "4350 steps of 10 ms"). ``caption_windows`` wraps
  every detector of a level with a step this way.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from detectors import DetectionResult, StructuralDetector, _format_times
from detectors.spike import SpikeDetector


class RobustSpikeDetector(SpikeDetector):
    """``SpikeDetector`` on the window in robust standard deviations from its median.

    Heights (above the median) and prominences are in robust standard
    deviations (MAD x 1.4826): by default a spike stands at least four above
    the median and four above its surroundings, which white noise of a few
    thousand samples rarely reaches.
    A window whose MAD is zero, such as step counts that are mostly zero, uses
    its standard deviation instead; a constant window has no spikes. Missing
    samples are left out before scaling, as in every TimeCap detector.
    """

    def __init__(self, min_height: float | None = 4.0, min_prominence: float = 4.0, top_k: int | None = 3,
                 **kwargs) -> None:
        super().__init__(min_height=min_height, min_prominence=min_prominence, top_k=top_k, **kwargs)

    def _detect(self, filtered_signal: np.ndarray, indices: np.ndarray) -> list[DetectionResult]:
        median = float(np.median(filtered_signal))
        scale = float(np.median(np.abs(filtered_signal - median))) * 1.4826
        if scale <= 0:
            scale = float(np.std(filtered_signal))
        if scale <= 0 or not np.isfinite(scale):
            return []
        return super()._detect((filtered_signal - median) / scale, indices)


@dataclass
class _StepResult(DetectionResult):
    """A detection whose caption names positions in units of ``step`` grid samples' unit."""

    step: int = 1

    def template_vars(self) -> dict:
        if self.event_type == "trend":
            return {"direction": self.direction, "start": self.start_minute * self.step,
                    "end": (self.end_minute + 1) * self.step}
        return {"times": _format_times([m * self.step for m in self.spike_minutes])}


class StepScaled(StructuralDetector):
    """Runs ``detector`` on the grid and names its positions in the unit: grid sample ``i`` is unit ``i * step``.

    The detection's window stays in grid samples, so caption spans are unchanged.
    """

    def __init__(self, detector: StructuralDetector, step: int) -> None:
        super().__init__(filter_zeros=detector.filter_zeros)
        self.detector = detector
        self.step = step

    def detect(self, raw_signal: np.ndarray) -> list[DetectionResult]:
        names = [f.name for f in fields(DetectionResult)]
        return [_StepResult(**{n: getattr(r, n) for n in names}, step=self.step)
                for r in self.detector.detect(raw_signal)]

    def _detect(self, filtered_signal, indices):  # pragma: no cover - detect() is overridden
        raise NotImplementedError
