#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Signals on an irregular time axis: values go on the grid by timestamp, gaps become missing.

TimeNet connectors never fill missing rows, so a minute signal with missing
rows is stored with only the timestamps that exist (CGMacros does this for
records with gaps). TimeCap must caption such a record like a regular record
with missing values.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from test_timenet_captions import needs_timenet

pytestmark = needs_timenet

MINUTE = 60_000_000
N_MINUTES = 180
GAPS = [5, 6, 20, 121]


def _irregular(values, offsets_us, dtype="float32", name="hr"):
    from timenet.dataset import Signal
    from timenet.types import TimeSeriesSpec

    return Signal.from_irregular(np.asarray(values, dtype=np.float32 if dtype != "bool" else bool),
                                 time_offsets_us=np.asarray(offsets_us, dtype=np.int64),
                                 spec=TimeSeriesSpec(spec_type=name, name=name, unit_value=None, dtype=dtype),
                                 name=name)


def _on_grid(signal, method=None, grid=MINUTE):
    from integrations.timenet.source import ChannelSource, _on_grid
    start, channels = _on_grid(0, [signal.name], [signal], {signal.name: ChannelSource(signal.name, method)},
                               grid, Counter())
    return start, channels[0]


def test_missing_rows_become_missing_values():
    kept = np.setdiff1d(np.arange(10), [3, 4])
    start, values = _on_grid(_irregular(kept * 1.0, 1_000 * MINUTE + kept * MINUTE))
    assert start == 1_000 * MINUTE + 0
    expected = np.arange(10, dtype=np.float32)
    expected[[3, 4]] = np.nan
    np.testing.assert_array_equal(values, expected)


def test_timestamps_between_grid_points_go_into_the_grid_sample_they_fall_in():
    start, values = _on_grid(_irregular([1, 2, 3], [0, 90_000_000, 4 * MINUTE + 59_000_000]))
    assert start == 0
    np.testing.assert_array_equal(values, [1, 2, np.nan, np.nan, 3])


def test_several_values_in_a_grid_sample_need_a_method():
    offsets = [0, 20_000_000, 40_000_000, MINUTE, 2 * MINUTE + 1]
    values = [1, -3, np.nan, np.nan, 5]
    with pytest.raises(ValueError, match="set its method"):
        _on_grid(_irregular(values, offsets))
    expected = {"mean": [-1, np.nan, 5], "sum": [-2, np.nan, 5], "min": [-3, np.nan, 5],
                "max": [1, np.nan, 5], "abs_mean": [2, np.nan, 5]}
    for method, want in expected.items():
        np.testing.assert_array_equal(_on_grid(_irregular(values, offsets), method)[1], want, err_msg=method)


def test_booleans_default_to_max():
    _, values = _on_grid(_irregular([False, True, False], [0, 1, MINUTE], dtype="bool", name="worn"))
    np.testing.assert_array_equal(values, [1, 0])


def _dataset(tmp_path):
    """Two records with the same minute values: one regular, one irregular with rows missing at GAPS."""
    from fractions import Fraction

    import pyarrow as pa
    from timenet.dataset import Record, RegularAxis, Signal, Source, TimeFDataset
    from timenet.types import DatasetMetadata, TimeSeriesSpec

    dataset = TimeFDataset(metadata=DatasetMetadata(
        dataset_id="timecap-test/irregular", dataset_version="1.0.0", name="Synthetic irregular minutes",
        description="Synthetic signals for the TimeCap tests.", license="MIT",
    ))
    t = np.arange(N_MINUTES)
    hr = (70 + 10 * np.sin(t / 30) + np.where(t >= 90, 0.2 * (t - 90), 0)).astype(np.float32)
    worn = (t % 60) < 50
    specs = {"hr": TimeSeriesSpec(spec_type="hr", name="Heart rate", unit_value=None, dtype="float32"),
             "worn": TimeSeriesSpec(spec_type="worn", name="Worn", unit_value=None, dtype="bool")}
    regular = tuple(
        Signal(name=name, time_axis=RegularAxis(period_us=Fraction(MINUTE)), spec=specs[name],
               data=pa.array(values))
        for name, values in (("hr", hr), ("worn", worn))
    )
    kept = np.setdiff1d(t, GAPS)
    irregular = tuple(
        Signal.from_irregular(values[kept], time_offsets_us=kept.astype(np.int64) * MINUTE, spec=specs[name],
                              name=name)
        for name, values in (("hr", hr), ("worn", worn))
    )
    for i, signals in enumerate((irregular, regular)):  # irregular first, so the generic profile sees it
        dataset.add_record(record=Record(sources=(Source(name="watch", signals=signals),),
                                         metadata={"row_id": f"r{i}"}))
    return dataset.write(path=tmp_path)


def test_irregular_record_is_captioned_like_a_regular_one_with_missing_values(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.profiles import PROFILES, caption_windows

    with TimeFReader.open(_dataset(tmp_path)) as reader:
        skipped = Counter()
        windows = list(caption_windows(reader, PROFILES["generic"], dataset_id="test", skipped=skipped))
    assert len(windows) == 2
    irregular, regular = (w.recording for w in windows)
    assert irregular.values.shape == regular.values.shape == (2, N_MINUTES)
    expected = regular.values.copy()
    expected[:, GAPS] = np.nan
    np.testing.assert_array_equal(irregular.values, expected)
    assert irregular.annotations and regular.annotations
    assert windows[0].start_us == windows[1].start_us == 0


def test_summary_reports_irregular_records_and_their_spacing(tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.summary import summarize

    with TimeFReader.open(_dataset(tmp_path)) as reader:
        hr = summarize(reader)["signals"]["hr"]
    assert hr["period"] == "1 minute; irregular in 1 of 2 records, usually 1 minute apart"
    assert hr["irregular_in"] == 0.5
