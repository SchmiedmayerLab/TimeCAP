#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""The generic profile's levels: long records are also captioned per day, 30 days and 365 days."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from test_timenet_any_rate import _signal, _write
from test_timenet_captions import needs_timenet

MINUTE, HOUR, DAY = 60_000_000, 3_600_000_000, 86_400_000_000


def _daily_wave(n, per_day, seed=0):
    """A daily rhythm with noise and one large spike in the middle."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    values = 70 + 10 * np.sin(2 * np.pi * t / per_day) + rng.normal(0, 1, n)
    values[n // 2] += 60
    return values


def _levels(reader):
    from integrations.timenet.profiles import PROFILES

    return {level.name: level for level in PROFILES["generic"].levels_for(reader)}


@needs_timenet
def test_a_record_shorter_than_two_days_gets_one_unnamed_level(tmp_path):
    from timenet.reader import TimeFReader

    path = _write(tmp_path, [[_signal(_daily_wave(1440, 1440), MINUTE, name="hr")]])
    with TimeFReader.open(path) as reader:
        levels = _levels(reader)
    assert list(levels) == [None]
    assert levels[None].window_samples is None


@needs_timenet
def test_seventy_days_of_minutes_are_captioned_per_day_per_month_and_whole(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.profiles import PROFILES, caption_windows

    path = _write(tmp_path, [[_signal(_daily_wave(70 * 1440, 1440), MINUTE, name="hr")]])
    with TimeFReader.open(path) as reader:
        levels = _levels(reader)
        windows = list(caption_windows(reader, PROFILES["generic"], dataset_id="t"))
        grids = {name: level.config(reader).time_unit for name, level in levels.items()}
    assert list(levels) == ["day", "month", "record"]
    assert grids == {"day": "minutes", "month": "hours", "record": "2 hours"}
    assert (levels["day"].window_samples, levels["month"].window_samples) == (1440, 720)
    assert Counter(w.level for w in windows) == {"day": 70, "month": 2, "record": 1}
    assert {w.recording.row_id.split(":")[1] for w in windows} == {"day", "month", "record"}
    by_level = {w.level: w for w in windows}
    assert by_level["day"].recording.channel_names == ("hr",)
    assert by_level["month"].recording.channel_names == ("hr", "hr:spread")  # 60 minutes per hour: spread too
    assert by_level["month"].recording.values.shape == (2, 720)
    texts = {level: " ".join(a.text for a in w.recording.annotations) for level, w in by_level.items()}
    assert "minute" in texts["day"] and "hour" in texts["month"]


@needs_timenet
def test_hourly_data_over_two_years_gets_day_month_and_year_levels(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.profiles import PROFILES, caption_windows

    path = _write(tmp_path, [[_signal(_daily_wave(800 * 24, 24), HOUR, name="hr")]])
    with TimeFReader.open(path) as reader:
        levels = _levels(reader)
        grids = {name: level.config(reader).time_unit for name, level in levels.items()}
        windows = list(caption_windows(reader, PROFILES["generic"], dataset_id="t"))
    assert list(levels) == ["day", "month", "year", "record"]
    # Hourly data is too slow for a minute grid: the day level moves to hours, 24 samples a day.
    assert grids == {"day": "hours", "month": "hours", "year": "days", "record": "days"}
    assert [levels[n].window_samples for n in ("day", "month", "year")] == [24, 720, 365]
    assert Counter(w.level for w in windows) == {"day": 800, "month": 26, "year": 2, "record": 1}


@needs_timenet
def test_daily_data_has_no_day_level(tmp_path):
    from timenet.reader import TimeFReader

    path = _write(tmp_path, [[_signal(_daily_wave(3 * 365, 7), DAY, name="steps")]])
    with TimeFReader.open(path) as reader:
        levels = _levels(reader)
        grids = {name: level.config(reader).time_unit for name, level in levels.items()}
    assert list(levels) == ["month", "year", "record"]  # a day would be one sample
    assert grids["month"] == "days" and levels["month"].window_samples == 30


@needs_timenet
def test_a_window_length_given_by_hand_keeps_one_level(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.profiles import PROFILES, caption_windows

    path = _write(tmp_path, [[_signal(_daily_wave(5 * 1440, 1440), MINUTE, name="hr")]])
    with TimeFReader.open(path) as reader:
        windows = list(caption_windows(reader, PROFILES["generic"], dataset_id="t", window_samples=720))
    assert {w.level for w in windows} == {None}
    assert len(windows) == 2  # five days on a 5-minute grid: 1440 samples, two windows of 720


@needs_timenet
def test_preview_picks_one_of_the_automatic_levels(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.preview import preview
    from integrations.timenet.profiles import PROFILES

    path = _write(tmp_path / "data", [[_signal(_daily_wave(5 * 1440, 1440), MINUTE, name="hr")]])
    with TimeFReader.open(path) as reader:
        result = preview(reader, PROFILES["generic"], tmp_path / "out", dataset_id="t", level="day", n_examples=2)
        with pytest.raises(ValueError, match="no level 'month'"):
            preview(reader, PROFILES["generic"], tmp_path / "out2", dataset_id="t", level="month")
    assert result["windows"] == 5
    assert list(result["stats"]) == ["day"]
