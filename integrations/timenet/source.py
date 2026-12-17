#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Read the records of a TimeNet dataset as TimeCap recordings.

Each record is cut into windows of ``window_samples`` samples (or kept whole),
and each window becomes one ``Recording`` with one channel per name in the
``ChannelConfig``. A channel is filled from the record's signal of the same
name; a record without that signal gets an all-missing channel.

Requirements on the signals, checked per record:

- They sit on a regular time axis, all with the same period, start and length.
  A profile with a ``windows`` function prepares the records itself instead,
  as for the native-rate datasets of the upstream TimeNet connectors.
- The period matches the config's ``time_unit`` (``minutes`` means one sample
  per minute), because captions name positions in that unit.
- Their values are in the units the config expects, with missing samples
  stored as nulls. Dataset-specific cleaning (unit conversion, placeholder
  zeros) belongs in the connector that builds the TimeNet dataset. Units are
  not compared with the signal's unit, because the same unit is often
  spelled differently ("bpm", "count/min").

A window's date is the record's ``date`` metadata moved forward by the
window's offset: by whole days for a date, exactly for a date and time. A
date that is neither is kept as it is.

Booleans are read as 0.0/1.0, and nulls as NaN.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from extractors import ChannelConfig
from timef.schema import Recording
from transformer import channel_has_data, channel_variance

# Sampling period of one TimeCap sample index, by ChannelConfig.time_unit.
PERIOD_US = {
    "seconds": 1_000_000,
    "minutes": 60_000_000,
    "hours": 3_600_000_000,
}


@dataclass(frozen=True)
class Window:
    """One captioned unit: a window of a parent record, as a TimeCap recording."""

    record_id: int
    """The record's ID in the parent dataset."""
    start_us: int
    """Time of the window's first sample on the record's timeline."""
    period_us: int
    recording: Recording


def iter_windows(reader, config: ChannelConfig, *, dataset_id: str, window_samples: int | None = None,
                 max_records: int | None = None, skipped: Counter | None = None,
                 windows=None) -> Iterator[Window]:
    """Yield the windows of every record of ``reader`` (a ``timenet.reader.TimeFReader``).

    ``windows``, when given, turns one record (read with its annotations) into windows itself, for a
    dataset that needs TimeCap's preparation first (see ``integrations/timenet/prepare.py``).

    ``skipped`` counts what was left out: records without any channel of the
    config (``no_channels``) and trailing samples that do not fill a window
    (``partial_window_samples``).
    """
    from timenet.reader import LoadPlan

    expected_period = PERIOD_US.get(config.time_unit)
    if expected_period is None:
        raise ValueError(f"no sampling period known for time_unit={config.time_unit!r}")
    skipped = Counter() if skipped is None else skipped
    records = reader.iter_records(with_annotations=windows is not None, load=LoadPlan.ALL_EAGER)
    for n, record in enumerate(records):
        if max_records is not None and n >= max_records:
            break
        if windows is not None:
            yield from windows(record, config, dataset_id=dataset_id)
            continue
        by_name = {signal.name: signal for signal in record.signals}
        signals = [by_name.get(name) for name in config.names]
        present = [signal for signal in signals if signal is not None]
        if not present:
            skipped["no_channels"] += 1
            continue
        start_us, n_values, period_us = _common_axis(record.id, present)
        if period_us != expected_period:
            raise ValueError(
                f"record {record.id}: sampling period {period_us} us does not match "
                f"time_unit={config.time_unit!r} ({expected_period} us)"
            )
        values = np.full((len(signals), n_values), np.nan, dtype=np.float32)
        for idx, signal in enumerate(signals):
            if signal is not None:
                values[idx] = signal_values(signal)

        size = n_values if window_samples is None else window_samples
        n_windows = n_values // size
        skipped["partial_window_samples"] += n_values - n_windows * size
        base_id = str(record.metadata.get("row_id") or f"{dataset_id}:{record.id}")
        for w in range(n_windows):
            row_id = base_id if size == n_values else f"{base_id}:{w * size}"
            offset_us = w * size * period_us
            yield Window(
                record_id=record.id,
                start_us=start_us + offset_us,
                period_us=period_us,
                recording=_recording(row_id, record.metadata, values[:, w * size:(w + 1) * size], config, signals,
                                     window_date(record.metadata.get("date", ""), offset_us)),
            )


def window_date(record_date, offset_us: int) -> str:
    """``record_date`` (an ISO date or date and time) moved forward by ``offset_us``; see the module notes."""
    text = str(record_date or "")
    if not text or offset_us == 0:
        return text
    offset = timedelta(microseconds=offset_us)
    try:
        return (date.fromisoformat(text) + timedelta(days=offset.days)).isoformat()
    except ValueError:
        pass
    try:
        return (datetime.fromisoformat(text) + offset).isoformat()
    except ValueError:
        return text


def _common_axis(record_id: int, signals) -> tuple[int, int, int]:
    from timenet.dataset import RegularAxis

    axes = set()
    for signal in signals:
        axis = signal.time_axis
        if not isinstance(axis, RegularAxis):
            raise ValueError(f"record {record_id}: signal {signal.name!r} is not on a regular time axis")
        if axis.period_us.denominator != 1:
            raise ValueError(f"record {record_id}: signal {signal.name!r} has a fractional period")
        axes.add((signal.span_us[0], signal.n_values, int(axis.period_us)))
    if len(axes) != 1:
        raise ValueError(f"record {record_id}: signals differ in start, length or period: {sorted(axes)}")
    return axes.pop()


def signal_values(signal) -> np.ndarray:
    """A signal's values as float32, with NaN for nulls and 0.0/1.0 for booleans."""
    import pyarrow as pa

    values = signal.to_arrow()
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    if pa.types.is_boolean(values.type):
        values = values.cast(pa.float32())
    return values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)


def _recording(row_id: str, metadata, values: np.ndarray, config: ChannelConfig, signals,
               window_date: str) -> Recording:
    units = []
    for name, signal in zip(config.names, signals):
        unit = config.meta[name][1] if name in config.meta else None
        if unit is None and signal is not None and signal.spec.unit_value is not None:
            unit = str(signal.spec.unit_value)
        units.append(unit)
    return Recording(
        row_id=row_id,
        user_id=str(metadata.get("user_id", "")),
        date=window_date,
        values=np.ascontiguousarray(values),
        channel_names=tuple(config.names),
        display_names=tuple(config.display_name(name) for name in config.names),
        units=tuple(units),
        has_any_data=channel_has_data(values),
        channel_variance=channel_variance(values),
    )
