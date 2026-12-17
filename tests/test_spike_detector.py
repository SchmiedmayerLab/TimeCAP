#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Spike detection gives the same peaks on every machine."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from detectors.spike import SpikeDetector, select_by_distance


def test_equally_high_peaks_keep_the_earlier_one():
    peaks = np.array([528, 535, 538, 567])
    assert select_by_distance(peaks, np.ones(4), 10).tolist() == [528, 538, 567]
    # Here the tie rule decides the answer: keeping the later peak would give [105].
    assert select_by_distance(np.array([100, 105]), np.ones(2), 10).tolist() == [100]


def test_higher_peak_wins_over_an_earlier_one():
    peaks = np.array([100, 105])
    assert select_by_distance(peaks, np.array([1.0, 2.0]), 10).tolist() == [105]


def test_spike_minutes_with_tied_heights():
    # The synthetic daily row whose flights-climbed spikes differed between macOS and Linux.
    signal = np.zeros(1440)
    signal[[528, 535, 538, 567, 595, 681, 746]] = 1.0
    detector = SpikeDetector(min_height=1.0, min_distance=10, min_width=1, top_k=4)
    (result,) = detector._detect(signal, np.arange(1440))
    assert result.spike_minutes == [528, 538, 567, 595]


def test_matches_scipy_when_heights_differ():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        signal = rng.normal(0, 1, 500).cumsum()
        expected, _ = find_peaks(signal, height=0.0, distance=15, prominence=0.5, width=2)
        detector = SpikeDetector(min_height=0.0, min_distance=15, min_prominence=0.5, min_width=2)
        results = detector._detect(signal, np.arange(500))
        found = sorted(results[0].spike_minutes) if results else []
        assert found == expected.tolist()


def _keep_highest_first(peaks: np.ndarray, heights: np.ndarray, distance: int) -> list[int]:
    """The rule written out slowly: from highest to lowest, ties earliest first, keep a peak
    unless a kept peak is closer than ``distance``."""
    kept: list[int] = []
    for _, peak in sorted(zip(-heights, peaks)):
        if all(abs(peak - other) >= distance for other in kept):
            kept.append(peak)
    return sorted(kept)


def test_ties_on_plateaus_and_integer_signals_follow_the_rule():
    # Integer-valued signals have many equally high peaks and flat-topped peaks,
    # the case where SciPy's order differs between machines.
    rng = np.random.default_rng(1)
    for _ in range(1000):
        signal = rng.integers(-2, 3, 300).cumsum()
        signal = np.repeat(signal, rng.integers(1, 4, len(signal)))  # widen some peaks to plateaus
        peaks, _ = find_peaks(signal)
        distance = int(rng.integers(2, 20))
        heights = signal[peaks].astype(float)
        assert select_by_distance(peaks, heights, distance).tolist() == _keep_highest_first(peaks, heights, distance)
