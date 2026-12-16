#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Caption on several levels: resampling to a level's grid, and a two-level profile end to end.

The end-to-end tests build a TimeNet dataset of two days with heart rate
sampled every second and steps every minute, and caption it with
``integrations/timenet/examples/heart_rate_steps.py``: heart rate per second in
one-hour windows, steps per hour in one-day windows.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from test_timenet_captions import needs_timenet

EXAMPLE = "integrations/timenet/examples/heart_rate_steps.py:PROFILE"
DAY_S = 24 * 3600
STEP_HOURS = (8, 12, 18)  # hours with a burst of walking


def test_resample_methods_ignore_missing_samples():
    from integrations.timenet.source import resample

    values = np.array([1, 2, np.nan, 4, np.nan, np.nan, 7], dtype=np.float32)
    np.testing.assert_array_equal(resample(values, 2, "mean"), [1.5, 4, np.nan])
    np.testing.assert_array_equal(resample(values, 2, "sum"), [3, 4, np.nan])
    np.testing.assert_array_equal(resample(values, 2, "min"), [1, 4, np.nan])
    np.testing.assert_array_equal(resample(values, 2, "max"), [2, 4, np.nan])
    assert resample(values, 1, "sum") is values


def test_profile_levels_need_distinct_names():
    from integrations.timenet.profiles import PROFILES, Level, Profile

    level = PROFILES["generic"].levels[0]
    with pytest.raises(ValueError, match="distinct names"):
        Profile("two unnamed levels", (level, level))
    with pytest.raises(ValueError, match="distinct names"):
        Profile("same name twice", (Level(level.config, level.annotator, name="a"),) * 2)


def test_load_profile_from_file_and_module():
    from integrations.timenet.examples import heart_rate_steps
    from integrations.timenet.profiles import PROFILES, load_profile

    assert load_profile("generic") is PROFILES["generic"]
    assert load_profile("integrations.timenet.examples.heart_rate_steps:PROFILE") is heart_rate_steps.PROFILE
    assert [level.name for level in load_profile(str(REPO_ROOT / EXAMPLE)).levels] == ["seconds", "hours"]
    with pytest.raises(ValueError, match="unknown profile"):
        load_profile("no-such-profile")


def _signals():
    """Two days: heart rate per second with one spike a day, steps per minute with three walks a day."""
    rng = np.random.default_rng(0)
    records = []
    for day in range(2):
        heart_rate = (65 + 3 * rng.standard_normal(DAY_S)).astype(np.float32)
        heart_rate[10 * 3600 + 600: 10 * 3600 + 660] += 50  # a one-minute spike at 10:10
        heart_rate[3 * 3600: 3 * 3600 + 120] = np.nan  # two minutes without a reading
        steps = rng.integers(0, 3, 24 * 60).astype(np.float32)
        for hour in STEP_HOURS:
            steps[hour * 60: hour * 60 + 30] = 100 + 10 * day  # 30 minutes of walking
        records.append({"heart_rate": heart_rate, "steps": steps})
    return records


@pytest.fixture(scope="module")
def registry(tmp_path_factory) -> Path:
    import pyarrow as pa
    from timenet.dataset import Record, RegularAxis, Signal, Source, TimeFDataset
    from timenet.types import DatasetMetadata, MissingReason, MissingValues, TimeSeriesSpec

    root = tmp_path_factory.mktemp("timenet_levels")
    dataset = TimeFDataset(metadata=DatasetMetadata(
        dataset_id="timecap-test/hr-steps", dataset_version="1.0.0", name="Synthetic heart rate and steps",
        description="Synthetic signals for the TimeCap tests.", license="MIT",
    ))
    missing = MissingValues(reason=MissingReason.NOT_RECORDED, description="no reading")
    periods = {"heart_rate": 1_000_000, "steps": 60_000_000}
    for day, values in enumerate(_signals()):
        signals = tuple(
            Signal(name=name, time_axis=RegularAxis(period_us=Fraction(periods[name])),
                   spec=TimeSeriesSpec(spec_type=name, name=name, unit_value=None, dtype="float32", missing=missing),
                   data=pa.array(v, type=pa.float32(), mask=np.isnan(v)))
            for name, v in values.items()
        )
        dataset.add_record(record=Record(sources=(Source(name="watch", signals=signals),),
                                         metadata={"row_id": f"day{day}"}))
    dataset.write(path=root)
    return root


@pytest.fixture(scope="module")
def child(registry) -> tuple[Path, str]:
    proc = subprocess.run([sys.executable, "scripts/caption_timenet.py",
                           str(registry / "timecap-test/hr-steps/1.0.0"), "--profile", EXAMPLE],
                          cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return registry / "timecap-test/hr-steps-timecap/0.1.0", proc.stdout


@needs_timenet
def test_hourly_level_resamples_each_channel_with_its_method(registry):
    from timenet.reader import TimeFReader

    from integrations.timenet.examples.heart_rate_steps import PROFILE
    from integrations.timenet.source import iter_windows

    hours = PROFILE.levels[1]
    with TimeFReader.open(registry / "timecap-test/hr-steps/1.0.0", sources_root=registry) as reader:
        windows = list(iter_windows(reader, hours.config(reader), dataset_id="x", window_samples=24,
                                    sources=hours.sources, level=hours.name))
    assert [w.recording.row_id for w in windows] == ["day0:hours", "day1:hours"]  # one window per record: no start
    for window, raw in zip(windows, _signals()):
        assert window.period_us == 3_600_000_000 and window.level == "hours"
        steps, hr_mean, hr_max = window.recording.values
        np.testing.assert_allclose(steps, raw["steps"].reshape(24, 60).sum(axis=1))
        hourly_hr = raw["heart_rate"].reshape(24, 3600)
        np.testing.assert_allclose(hr_mean, np.nanmean(hourly_hr, axis=1), rtol=1e-5)
        np.testing.assert_allclose(hr_max, np.nanmax(hourly_hr, axis=1))


@needs_timenet
def test_resampling_without_a_method_is_refused(registry):
    from timenet.reader import TimeFReader

    from integrations.timenet.examples.heart_rate_steps import PROFILE
    from integrations.timenet.source import iter_windows

    hours = PROFILE.levels[1]
    with TimeFReader.open(registry / "timecap-test/hr-steps/1.0.0", sources_root=registry) as reader:
        with pytest.raises(ValueError, match="set its method"):
            next(iter_windows(reader, hours.config(reader), dataset_id="x", level="hours"))


@needs_timenet
def test_two_levels_write_one_child(registry, child):
    from integrations.timenet.child import read_captions

    child_dir, stdout = child
    assert "level seconds: 48 windows" in stdout and "level hours: 2 windows" in stdout
    captions = read_captions(child_dir, sources_root=registry)
    by_level = Counter(row_id.split(":")[1] for row_id in captions)
    assert by_level == {"seconds": 48, "hours": 2}
    assert sorted(r for r in captions if ":seconds:" in r)[:2] == ["day0:seconds:0", "day0:seconds:10800"]

    # Step spikes are found per hour, at the hours of the walks, and named in hours.
    for day in range(2):
        spikes = [c for c in captions[f"day{day}:hours"] if c.caption_type == "structural" and c.channel_idxs == (0,)]
        assert spikes and {c.window[0] for c in spikes} <= set(STEP_HOURS), [c.text for c in spikes]
        assert all("hour" in c.text and "minute" not in c.text for c in spikes)
    # The heart rate spike at 10:10 is found per second, in the window of hour 10, and named in seconds.
    hr = [c for c in captions["day0:seconds:36000"] if c.caption_type == "structural"]
    assert any(600 <= c.window[0] <= 660 for c in hr), [c.text for c in hr]
    assert all("second" in c.text for c in hr)


@needs_timenet
def test_captions_store_their_level(registry, child):
    from timenet.reader import TimeFReader

    child_dir, _ = child
    with TimeFReader.open(child_dir, sources_root=registry) as reader:
        rows = reader.read_annotation_table().to_pylist()
    occurrences = [json.loads(row["metadata"]) for row in rows]
    assert {(o["timecap_level"], o["timecap_period_us"]) for o in occurrences} == {
        ("seconds", 1_000_000), ("hours", 3_600_000_000)}
    assert all(o["timecap_row_id"].split(":")[1] == o["timecap_level"] for o in occurrences)
