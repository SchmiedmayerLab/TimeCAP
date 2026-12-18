#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Captioning TimeNet signals of any sampling rate.

Grids with a step (``10 milliseconds``), millisecond and day grids, rates that
do not divide the grid (256 Hz on 10 ms), the ``std`` spread, robust spikes,
and the generic profile choosing its grid.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from conftest import REPO_ROOT
from test_timenet_captions import needs_timenet


@pytest.mark.parametrize("time_unit, period", [
    ("minutes", 60_000_000), ("10 milliseconds", 10_000), ("15 minutes", 900_000_000), ("1 day", 86_400_000_000),
    ("milliseconds", 1_000),
])
def test_grid_period(time_unit, period):
    from integrations.timenet.source import grid_period_us
    assert grid_period_us(time_unit) == period


@pytest.mark.parametrize("time_unit", ["fortnights", "0 seconds", "1.5 seconds", "10 20 seconds", ""])
def test_unreadable_grids_are_refused(time_unit):
    from integrations.timenet.source import grid_period_us
    with pytest.raises(ValueError, match="cannot read time_unit"):
        grid_period_us(time_unit)


@pytest.mark.parametrize("slowest, duration, grid", [
    (60_000_000, 86_400_000_000, "minutes"),                # a day of minute data
    (4_000, 10_000_000, "10 milliseconds"),                 # 10 s of 250 Hz ECG
    (1e6 / 48_000, 1_000_000, "milliseconds"),              # 1 s of 48 kHz vibration
    (3_600_000_000, 30 * 86_400_000_000, "hours"),          # a month of hourly energy
    (3_600_000_000, 5 * 365 * 86_400_000_000, "2 days"),    # five years of hourly energy
    (1_000_000, None, "seconds"),                           # no duration: the slowest signal decides
])
def test_choose_grid(slowest, duration, grid):
    from integrations.timenet.source import choose_grid
    assert choose_grid(slowest, duration) == grid


def test_std_is_the_spread_within_each_grid_sample():
    from integrations.timenet.source import resample

    values = np.array([1, 3, 5, 5, np.nan, 2, np.nan, np.nan], dtype=np.float32)
    np.testing.assert_array_equal(resample(values, 2, "std"), [1, 0, 0, np.nan])
    np.testing.assert_array_equal(resample(values[:2], 1, "std"), [0, 0])


def _signal(values, period_us, name="x", dtype="float32"):
    import pyarrow as pa
    from timenet.dataset import RegularAxis, Signal
    from timenet.types import TimeSeriesSpec

    return Signal(name=name, time_axis=RegularAxis(period_us=Fraction(period_us)),
                  spec=TimeSeriesSpec(spec_type=name, name=name, unit_value=None, dtype=dtype),
                  data=pa.array(np.asarray(values, dtype=np.float32)))


def _on_grid(signal, grid, method=None):
    from integrations.timenet.source import ChannelSource, _on_grid
    skipped = Counter()
    _, channels = _on_grid(0, [signal.name], [signal], {signal.name: ChannelSource(signal.name, method)}, grid, skipped)
    return channels[0], skipped


@needs_timenet
@pytest.mark.parametrize("hz, grid", [(256, 10_000), (360, 10_000), (44_100, 1_000), (3, 1_000_000)])
def test_rates_that_do_not_divide_the_grid_go_in_by_time(hz, grid):
    n = int(hz * 2.5)  # 2.5 grid-unrelated seconds
    period = Fraction(1_000_000, hz)
    values = np.arange(n, dtype=np.float32)
    got, skipped = _on_grid(_signal(values, period), grid, "mean")
    times = np.array([i * period for i in range(n)], dtype=object)
    slot = np.array([int(t // grid) for t in times])
    n_slots = int(n * period // grid)
    expected = [values[slot == k].mean() for k in range(n_slots)]
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    assert skipped["partial_bin_samples"] == int((slot >= n_slots).sum())


@needs_timenet
def test_a_rate_that_divides_the_grid_is_resampled_as_before():
    from integrations.timenet.source import resample

    values = np.random.default_rng(0).normal(size=1000).astype(np.float32)
    got, _ = _on_grid(_signal(values, Fraction(15625, 4)), 1_000_000, "max")  # 256 Hz on seconds
    np.testing.assert_array_equal(got, resample(values, 256, "max"))


@needs_timenet
def test_signals_coarser_than_the_grid_are_refused():
    with pytest.raises(ValueError, match="more coarsely than the grid"):
        _on_grid(_signal(np.ones(10), 60_000_000), 1_000_000)


@needs_timenet
def test_aggregating_needs_a_method():
    with pytest.raises(ValueError, match="set its method"):
        _on_grid(_signal(np.ones(512), Fraction(1_000_000, 256)), 10_000)


def test_robust_spikes_ignore_missing_samples_and_units():
    from integrations.timenet.detectors import RobustSpikeDetector

    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    x[150] += 12
    x[[10, 11, 200]] = np.nan
    detector = RobustSpikeDetector()
    found = detector.detect(x)
    assert [r.spike_minutes for r in found] == [[150]]
    assert [r.spike_minutes for r in detector.detect(1000 * x + 50)] == [[150]]  # any unit or level
    assert detector.detect(np.full(100, 3.0)) == []
    steps = np.zeros(300)
    steps[[40, 41, 42]] = [80, 95, 70]  # mostly zero: MAD is 0, so the standard deviation scales
    assert detector.detect(steps)[0].spike_minutes[0] == 41


def test_step_scaled_names_positions_in_the_unit_and_keeps_windows():
    from detectors.trend import TrendDetector
    from integrations.timenet.detectors import RobustSpikeDetector, StepScaled

    x = np.random.default_rng(2).normal(size=200)
    x[43] += 15
    plain, scaled = RobustSpikeDetector().detect(x)[0], StepScaled(RobustSpikeDetector(), 10).detect(x)[0]
    assert plain.template_vars()["times"] == "43" and scaled.template_vars()["times"] == "430"
    assert scaled.window == plain.window == (43, 43)
    ramp = np.r_[np.zeros(100), np.linspace(0, 20, 100)] + np.random.default_rng(3).normal(0, 0.2, 200)
    trend = StepScaled(TrendDetector(), 5).detect(ramp)[0]
    assert trend.template_vars()["start"] == 5 * trend.start_minute
    assert trend.template_vars()["end"] == 5 * (trend.end_minute + 1)


@pytest.mark.parametrize("derived, source, old, new", [
    ("templates_milliseconds.json", "templates_wesad.json", "second", "millisecond"),
    ("templates_daily.json", "templates_hourly.json", "hour", "day"),
])
def test_derived_templates_match_their_source(derived, source, old, new):
    text = (REPO_ROOT / "templates" / source).read_text()
    text = re.sub(rf"\b{old}\b", new, re.sub(rf"\b{old}s\b", f"{new}s", text))
    assert (REPO_ROOT / "templates" / derived).read_text() == text
    json.loads(text)


def _write(tmp_path, signals_per_record, name="Synthetic fast signals"):
    from timenet.dataset import Record, Source, TimeFDataset
    from timenet.types import DatasetMetadata

    dataset = TimeFDataset(metadata=DatasetMetadata(
        dataset_id="timecap-test/any-rate", dataset_version="1.0.0", name=name,
        description="Synthetic signals for the TimeCap tests.", license="MIT",
    ))
    for i, signals in enumerate(signals_per_record):
        dataset.add_record(record=Record(sources=(Source(name="device", signals=tuple(signals)),),
                                         metadata={"row_id": f"r{i}"}))
    return dataset.write(path=tmp_path)


def _ecg(seconds=10, hz=250, burst_at=4.3, seed=0):
    """A 1.2 Hz wave with a two-second burst of large waves and one step up of the baseline."""
    t = np.arange(int(seconds * hz)) / hz
    rng = np.random.default_rng(seed)
    wave = np.sin(2 * np.pi * 1.2 * t) * np.where((t >= burst_at) & (t < burst_at + 0.2), 8, 1)
    return (wave + rng.normal(0, 0.05, len(t))).astype(np.float32)


@needs_timenet
def test_generic_profile_captions_250_hz_on_a_10_ms_grid(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.profiles import PROFILES, caption_windows, generic_config

    path = _write(tmp_path, [[_signal(_ecg(seed=i), 4_000, name="ecg")] for i in range(2)])
    with TimeFReader.open(path) as reader:
        config = generic_config(reader)
        windows = list(caption_windows(reader, PROFILES["generic"], dataset_id="t"))
    assert config.time_unit == "10 milliseconds"
    assert config.names == ["ecg"]  # 2.5 samples per grid sample: averaged, no spread channel
    window = windows[0]
    assert window.period_us == 10_000 and window.recording.values.shape == (1, 1000)
    texts = [a.text for a in window.recording.annotations]
    assert any("millisecond" in t for t in texts)
    for annotation in window.recording.annotations:
        if annotation.caption_type == "structural" and "spike" in annotation.text.lower():
            numbers = [int(n) for n in re.findall(r"\d+", annotation.text.split("millisecond")[-1])]
            assert numbers[0] == 10 * annotation.window[0]  # positions in ms, spans in grid samples


@needs_timenet
def test_generic_profile_adds_a_spread_channel_for_much_faster_signals(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.profiles import PROFILES, caption_windows, generic_config

    # 10 minutes of 250 Hz and a once-a-second rate: the grid is a second, 250 times the wave's period.
    records = [[_signal(_ecg(seconds=600, burst_at=300, seed=i), 4_000, name="ecg"),
                _signal(np.full(600, 70.0) + i, 1_000_000, name="rate")] for i in range(2)]
    with TimeFReader.open(_write(tmp_path, records)) as reader:
        config = generic_config(reader)
        windows = list(caption_windows(reader, PROFILES["generic"], dataset_id="t"))
    assert config.time_unit == "seconds"
    assert config.names == ["ecg", "ecg:spread", "rate"]
    assert config.display_name("ecg:spread") == "spread of ecg"
    spread = windows[0].recording.values[1]
    assert np.nanargmax(spread) in (300, 301)  # the burst
    assert any("spread of ecg" in a.text.lower() and "second 30" in a.text for a in windows[0].recording.annotations
               if a.caption_type == "structural")
    assert windows[0].signal_names == ("ecg", "ecg", "rate")


@needs_timenet
def test_a_stepped_grid_refuses_captions_that_cannot_scale_positions(tmp_path):
    from dataclasses import replace

    from timenet.reader import TimeFReader

    from annotator import Annotator
    from extractors.semantic import SemanticExtractor
    from extractors.statistical import StatisticalExtractor
    from integrations.timenet.profiles import Level, Profile, caption_windows, generic_config

    def semantic_annotator(config):
        return Annotator([StatisticalExtractor(config), SemanticExtractor(config)])

    profile = Profile("stepped with semantic captions",
                      (Level(lambda r: replace(generic_config(r), time_unit="10 milliseconds"), semantic_annotator),))
    path = _write(tmp_path, [[_signal(_ecg(), 4_000, name="ecg")]])
    with TimeFReader.open(path) as reader, pytest.raises(ValueError, match="only TimeCap's StatisticalExtractor"):
        list(caption_windows(reader, profile, dataset_id="t"))


@needs_timenet
def test_summary_suggests_a_grid(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.summary import format_summary, summarize

    path = _write(tmp_path, [[_signal(_ecg(seed=i), 4_000, name="ecg")] for i in range(3)])
    with TimeFReader.open(path) as reader:
        summary = summarize(reader)
    assert summary["suggested_grid"] == "10 milliseconds"
    assert "Suggested grid: 10 milliseconds" in format_summary(summary)
