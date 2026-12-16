#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Build TimeNet datasets from the synthetic test datasets, as a connector would.

Each recording that TimeCap's transformer produces becomes one TimeNet record
with one signal per channel, in TimeCap's units, missing samples as nulls and
on/off channels as booleans. The record keeps the recording's ``row_id``, so
captions made through TimeNet can be compared with the lean export snapshots.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow as pa

from integrations.timenet.source import PERIOD_US

ACCESS_URL = "https://example.org/synthetic-terms"


def _source(variant: str, dataset_dir: Path):
    if variant == "daily":
        from mhc.constants import MHC_CHANNEL_CONFIG
        from mhc.dataset import MHCDataset
        from mhc.transformer import MHCTransformer
        return MHCDataset(dataset_dir=str(dataset_dir)), MHCTransformer(), MHC_CHANNEL_CONFIG
    if variant == "weekly":
        from mhc_weekly.constants import WEEKLY_CHANNEL_CONFIG
        from mhc_weekly.dataset import WeeklyMHCDataset
        from mhc_weekly.transformer import WeeklyMHCTransformer
        return WeeklyMHCDataset(dataset_dir=str(dataset_dir)), WeeklyMHCTransformer(), WEEKLY_CHANNEL_CONFIG
    from wesad.constants import WESAD_CHANNEL_CONFIG
    from wesad.dataset import WESADDataset
    from wesad.transformer import WESADTransformer
    return WESADDataset(dataset_dir=str(dataset_dir)), WESADTransformer(), WESAD_CHANNEL_CONFIG


def _is_binary(name: str, unit: str | None) -> bool:
    return unit == "binary" or name.startswith(("sleep:", "workout:"))


def build_parent(variant: str, dataset_dir: Path, registry: Path) -> Path:
    """Write the synthetic ``variant`` dataset as TimeNet dataset ``timecap-test/<variant>``."""
    from timenet.dataset import Record, RegularAxis, Signal, Source, TimeFDataset
    from timenet.types import DatasetMetadata, MissingReason, MissingValues, TimeSeriesSpec

    dataset, transformer, config = _source(variant, dataset_dir)
    axis = RegularAxis(period_us=Fraction(PERIOD_US[config.time_unit]))
    missing = MissingValues(reason=MissingReason.NOT_RECORDED, description="NaN in the TimeCap recording")
    parent = TimeFDataset(metadata=DatasetMetadata(
        dataset_id=f"timecap-test/{variant}", dataset_version="1.0.0", name=f"Synthetic {variant}",
        description="Synthetic signals for the TimeCap tests.", license="MIT",
        access="restricted", access_url=ACCESS_URL,
    ))
    for i in range(len(dataset)):
        recording = transformer.transform_row(dataset[i])
        signals = []
        for idx, (name, unit) in enumerate(zip(recording.channel_names, recording.units)):
            values = recording.values[idx]
            nan = np.isnan(values)
            if _is_binary(name, unit):
                dtype, data = "bool", pa.array(values == 1.0, type=pa.bool_(), mask=nan)
            else:
                dtype, data = "float32", pa.array(values, type=pa.float32(), mask=nan)
            spec = TimeSeriesSpec(spec_type=name, name=recording.display_names[idx], unit_value=None,
                                  dtype=dtype, missing=missing)
            signals.append(Signal(name=name, spec=spec, time_axis=axis, data=data))
        parent.add_record(record=Record(
            sources=(Source(name="channels", signals=tuple(signals)),),
            metadata={"row_id": recording.row_id, "user_id": recording.user_id, "date": recording.date},
        ))
    return parent.write(path=registry)


DAY_S = 24 * 3600
STEP_HOURS = (8, 12, 18)  # hours with a burst of walking


def hr_steps_signals():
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


def build_hr_steps(registry: Path) -> Path:
    """Write ``timecap-test/hr-steps``: two days, heart rate every second and steps every minute."""
    from timenet.dataset import Record, RegularAxis, Signal, Source, TimeFDataset
    from timenet.types import DatasetMetadata, MissingReason, MissingValues, TimeSeriesSpec

    dataset = TimeFDataset(metadata=DatasetMetadata(
        dataset_id="timecap-test/hr-steps", dataset_version="1.0.0", name="Synthetic heart rate and steps",
        description="Synthetic signals for the TimeCap tests.", license="MIT",
    ))
    missing = MissingValues(reason=MissingReason.NOT_RECORDED, description="no reading")
    periods = {"heart_rate": 1_000_000, "steps": 60_000_000}
    for day, values in enumerate(hr_steps_signals()):
        signals = tuple(
            Signal(name=name, time_axis=RegularAxis(period_us=Fraction(periods[name])),
                   spec=TimeSeriesSpec(spec_type=name, name=name, unit_value=None, dtype="float32", missing=missing),
                   data=pa.array(v, type=pa.float32(), mask=np.isnan(v)))
            for name, v in values.items()
        )
        dataset.add_record(record=Record(sources=(Source(name="watch", signals=signals),),
                                         metadata={"row_id": f"day{day}"}))
    return dataset.write(path=registry)
