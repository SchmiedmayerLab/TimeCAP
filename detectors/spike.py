#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_prominences, peak_widths

from detectors import DetectionResult, StructuralDetector


class SpikeDetector(StructuralDetector):
    """Detects peaks using a minimal SciPy-backed configuration."""

    def __init__(
        self,
        filter_zeros: bool = False,
        min_height: float | None = None,
        min_prominence: float = 0.0,
        min_distance: int = 1,
        min_width: int = 1,
        top_k: int | None = None,
        max_cluster_peaks: int = 2,
        soft_top_k_margin: float = 0.90,
    ) -> None:
        super().__init__(filter_zeros=filter_zeros)
        self.min_height = min_height
        self.min_prominence = min_prominence
        self.min_distance = max(1, min_distance)
        self.min_width = max(1, min_width)
        self.top_k = top_k
        self.max_cluster_peaks = max(1, max_cluster_peaks)
        self.soft_top_k_margin = min(max(float(soft_top_k_margin), 0.0), 1.0)

    def _detect(self, filtered_signal: np.ndarray, indices: np.ndarray) -> list[DetectionResult]:
        # Same steps as find_peaks(height=, distance=, prominence=, width=), but
        # with our own distance step: SciPy breaks ties between equally high
        # peaks with NumPy's unstable sort, which orders ties differently on
        # different machines (for example macOS and Linux).
        x = np.asarray(filtered_signal, dtype=float)
        peaks, _ = find_peaks(x, height=self.min_height)
        peaks = select_by_distance(peaks, x[peaks], self.min_distance)
        if len(peaks) == 0:
            return []
        prominences, left_bases, right_bases = peak_prominences(x, peaks)
        keep = prominences >= self.min_prominence
        peaks, prominences, left_bases, right_bases = (
            peaks[keep], prominences[keep], left_bases[keep], right_bases[keep]
        )
        if len(peaks) == 0:
            return []
        widths = peak_widths(x, peaks, rel_height=0.5, prominence_data=(prominences, left_bases, right_bases))[0]
        keep = widths >= self.min_width
        peaks, prominences, widths = peaks[keep], prominences[keep], widths[keep]
        if len(peaks) == 0:
            return []

        scores = prominences + 0.25 * widths
        raw_minutes = indices[peaks]
        order = np.lexsort((raw_minutes, -scores))
        if self.top_k is not None:
            order = order[:self.top_k]

        minutes = [int(m) for m in raw_minutes[order]]
        max_score = float(scores[order[0]])
        event_type = "spike" if len(minutes) == 1 else "spike_multi"
        return [DetectionResult(event_type=event_type, spike_minutes=minutes, score=max_score)]


def select_by_distance(peaks: np.ndarray, heights: np.ndarray, distance: int) -> np.ndarray:
    """Drop peaks closer than ``distance`` samples to a higher one, like SciPy's ``distance``.

    Peaks are visited from highest to lowest, and equally high peaks from
    earliest to latest, so the result is the same on every machine. A visited
    peak that is still kept removes the peaks less than ``distance`` away.
    """
    if distance <= 1 or len(peaks) < 2:
        return peaks
    keep = np.ones(len(peaks), dtype=bool)
    for j in np.lexsort((peaks, -heights)):
        if not keep[j]:
            continue
        k = j - 1
        while k >= 0 and peaks[j] - peaks[k] < distance:
            keep[k] = False
            k -= 1
        k = j + 1
        while k < len(peaks) and peaks[k] - peaks[j] < distance:
            keep[k] = False
            k += 1
    return peaks[keep]
