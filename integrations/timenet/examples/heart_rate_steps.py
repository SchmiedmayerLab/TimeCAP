#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Caption heart rate per second and steps per hour in one run.

For a TimeNet dataset whose records have a ``heart_rate`` signal (bpm, for
example one sample per second) and a ``steps`` signal (step counts, at any
period that divides an hour). Two levels:

- ``seconds``: heart rate on a one-second grid in one-hour windows, with
  statistical captions and trend and spike captions.
- ``hours``: steps summed per hour, plus the hourly mean and maximum heart
  rate derived from the same per-second signal, in one-day windows. Step
  spikes are found on this grid, so an hour with many steps is a spike, not
  the seconds within it.

Run it with::

    python scripts/caption_timenet.py <version_dir> \\
        --profile integrations/timenet/examples/heart_rate_steps.py:PROFILE

Copy this file to caption other signals: change the channel names, units,
detector settings (in samples of the level's grid) and resample methods.
Each level's templates must match its grid (``templates_for``), so captions
name positions in the right unit.
"""
from __future__ import annotations

from annotator import Annotator
from detectors.spike import SpikeDetector
from detectors.trend import TrendDetector
from extractors import ChannelConfig
from extractors.statistical import StatisticalExtractor
from extractors.structural import StructuralExtractor
from integrations.timenet.profiles import Level, Profile, templates_for
from integrations.timenet.source import ChannelSource


def _seconds_config(_reader) -> ChannelConfig:
    return ChannelConfig(
        names=["heart_rate"],
        meta={"heart_rate": ("heart rate", "bpm", 0)},
        continuous=frozenset({"heart_rate"}),
        detectors={"heart_rate": [TrendDetector(), SpikeDetector(min_prominence=15.0, min_distance=60, top_k=3)]},
        time_unit="seconds",
        templates_path=templates_for("seconds"),
    )


def _hours_config(_reader) -> ChannelConfig:
    return ChannelConfig(
        names=["steps", "heart_rate_mean", "heart_rate_max"],
        meta={
            "steps": ("steps", "steps", 0),
            "heart_rate_mean": ("mean heart rate", "bpm", 0),
            "heart_rate_max": ("maximum heart rate", "bpm", 0),
        },
        continuous=frozenset({"steps", "heart_rate_mean", "heart_rate_max"}),
        detectors={
            "steps": [SpikeDetector(min_height=500.0, min_distance=2, top_k=3)],
            "heart_rate_mean": [TrendDetector(min_window=3)],
        },
        time_unit="hours",
        templates_path=templates_for("hours"),
    )


def _annotator(config: ChannelConfig) -> Annotator:
    return Annotator([StatisticalExtractor(config), StructuralExtractor(config)])


PROFILE = Profile(
    "Heart rate per second (one-hour windows) and steps per hour (one-day windows).",
    (
        Level(_seconds_config, _annotator, window_samples=3600, name="seconds"),
        Level(_hours_config, _annotator, window_samples=24, name="hours", sources={
            "steps": ChannelSource("steps", "sum"),
            "heart_rate_mean": ChannelSource("heart_rate", "mean"),
            "heart_rate_max": ChannelSource("heart_rate", "max"),
        }),
    ),
)
