#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Turn records of the upstream TimeNet datasets into TimeCap recordings.

The TimeNet connectors ``openmhc/openmhc-daily`` (and its subset ``openmhc/openmhc-xs-daily``) and
``wesad/wesad`` keep each source at its native rate, in its own units, with no value changed.
TimeCap's preparation happens here, with the same code as TimeCap's own loaders, so captions from
either path agree:

- OpenMHC: each day of a record goes through ``MHCTransformer`` (heart rate from beats per second
  to bpm, placeholder zeros to missing), one 1440-minute window per day.
- WESAD: the native signals go through ``wesad_channel_values``, the 1 Hz binning of the raw
  pickle path, with the label channels rebuilt from the ``condition`` intervals.
"""
from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone

import numpy as np

from extractors import ChannelConfig
from integrations.timenet.source import Window, signal_values
from transformer import channel_has_data

MINUTE_US = 60_000_000
DAY_US = 1440 * MINUTE_US
SECOND_US = 1_000_000


def _regular_axis(record_id, signal) -> tuple[int, float]:
    from timenet.dataset import RegularAxis

    axis = signal.time_axis
    if not isinstance(axis, RegularAxis):
        raise ValueError(f"record {record_id}: signal {signal.name!r} is not on a regular time axis")
    return int(axis.offset_us), float(axis.period_us)


def _value(annotation):
    value = getattr(annotation.value, "value", annotation.value)
    return value


# ---------------------------------------------------------------------------------------------- OpenMHC


def openmhc_windows(record, config: ChannelConfig, *, dataset_id: str) -> Iterator[Window]:
    """One window per day of an OpenMHC or OpenMHC-XS record, cleaned by ``MHCTransformer``."""
    from mhc.transformer import MHCTransformer

    by_name = {signal.name: signal for signal in record.signals}
    missing = [name for name in config.names if name not in by_name]
    if missing:
        raise ValueError(f"record {record.id}: no signal for channels {missing}")
    axes = {(*_regular_axis(record.id, by_name[name]), by_name[name].n_values) for name in config.names}
    if len(axes) != 1:
        raise ValueError(f"record {record.id}: channels differ in start, period or length: {sorted(axes)}")
    (offset_us, period_us, n_values), = axes
    if period_us != MINUTE_US or offset_us % DAY_US or n_values % 1440:
        raise ValueError(f"record {record.id}: expected whole days at one sample per minute")

    values = np.stack([signal_values(by_name[name]) for name in config.names])
    participant = str(record.metadata["participant"])
    first_day = date.fromisoformat(str(record.metadata["first_day"]))
    nonwear = {annotation.span.start_us: float(_value(annotation))
               for annotation in record.annotations if annotation.key == "nonwear_minutes"}
    transformer = MHCTransformer(config)
    units = [config.meta.get(name, ("", None, 0))[1] for name in config.names]
    for day in range(n_values // 1440):
        data = values[:, day * 1440:(day + 1) * 1440]
        start_us = offset_us + day * DAY_US
        total_nonwear = nonwear.get(start_us)
        row = {
            "user_id": participant,
            "date": (first_day + timedelta(days=day)).isoformat(),
            "data": data,
            "has_any_data": channel_has_data(data),
            "minutes_nonzero_or_nan": ((data != 0) | np.isnan(data)).sum(axis=1).astype(np.float32),
            "channel_names": list(config.names),
            "channel_units": units,
            "total_nonwear_minutes": total_nonwear,
            "wear_pct": None if total_nonwear is None else (1440 - total_nonwear) / 1440 * 100,
        }
        yield Window(record_id=record.id, start_us=start_us, period_us=MINUTE_US,
                     recording=transformer.transform_row(row))


# ------------------------------------------------------------------------------------------------ WESAD

_CHEST = {"ACC": ("acc_x", "acc_y", "acc_z"), "EMG": ("emg",), "EDA": ("eda",), "Temp": ("temp",), "Resp": ("resp",)}
_WRIST = {"ACC": ("acc_x", "acc_y", "acc_z"), "BVP": ("bvp",), "EDA": ("eda",), "TEMP": ("temp",)}
_CONDITION_CODES = {"baseline": 1, "stress": 2, "amusement": 3, "meditation": 4}
CHEST_RATE_HZ = 700


def wesad_windows(record, config: ChannelConfig, *, dataset_id: str) -> Iterator[Window]:
    """The whole session of a ``wesad/wesad`` record at 1 Hz, as TimeCap's raw pickle path builds it."""
    from wesad.constants import WESAD_CHANNEL_META, WESAD_CHANNEL_NAMES
    from wesad.transformer import WESADTransformer, wesad_channel_values

    if list(config.names) != list(WESAD_CHANNEL_NAMES):
        raise ValueError("the wesad profile needs WESAD_CHANNEL_CONFIG")
    sources = {source.name: {signal.name: signal for signal in source.signals} for source in record.sources}
    chest_signals, wrist_signals = sources["RespiBAN Professional"], sources["Empatica E4"]

    def stacked(signals, names):
        columns = [signal_values(signals[name]) for name in names]
        return np.stack(columns, axis=1) if len(columns) > 1 else columns[0]

    chest = {key: stacked(chest_signals, names) for key, names in _CHEST.items()}
    wrist = {key: stacked(wrist_signals, names) for key, names in _WRIST.items()}

    # The 700 Hz protocol codes, from the condition intervals; other samples get 0 (transient).
    n_chest = len(chest["EDA"])
    labels = np.zeros(n_chest, dtype=np.int16)
    for annotation in record.annotations:
        if annotation.key == "condition":
            start = round(annotation.span.start_us * CHEST_RATE_HZ / SECOND_US)
            end = round(annotation.span.end_us * CHEST_RATE_HZ / SECOND_US)
            labels[start:end] = _CONDITION_CODES[str(_value(annotation))]

    hr = wrist_signals["hr"]
    hr_offset_us, hr_period_us = _regular_axis(record.id, hr)
    if hr_period_us != SECOND_US:
        raise ValueError(f"record {record.id}: heart rate is not at 1 Hz")
    hr_offsets_seconds = np.arange(hr.n_values, dtype=np.float32) + np.float32(hr_offset_us / SECOND_US)

    values = wesad_channel_values(chest, wrist, labels, signal_values(hr), hr_offsets_seconds)
    subject = str(record.metadata["subject"])
    session_unix_start = record.start_time.timestamp / SECOND_US
    row = {
        "user_id": subject,
        "date": datetime.fromtimestamp(session_unix_start, tz=timezone.utc).isoformat(),
        "session_unix_start": session_unix_start,
        "values": values,
        "has_any_data": channel_has_data(values),
        "channel_names": list(WESAD_CHANNEL_NAMES),
        "channel_units": [WESAD_CHANNEL_META[name][1] for name in WESAD_CHANNEL_NAMES],
    }
    yield Window(record_id=record.id, start_us=0, period_us=SECOND_US,
                 recording=WESADTransformer(config).transform_row(row))
