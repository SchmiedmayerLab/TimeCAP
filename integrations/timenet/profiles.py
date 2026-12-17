#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Caption profiles: which channels and extractors to use on a TimeNet dataset.

- ``mhc-daily``, ``mhc-weekly`` and ``wesad`` use the same channel configs
  and extractors (``mhc.annotator``, ``wesad.annotator``) as
  ``scripts/export_captions.py`` and ``scripts/export_wesad_captions.py``. They expect signals named like the
  config's channels (for example ``hk_watch:HKQuantityTypeIdentifierHeartRate``),
  in TimeCap's units (heart rate in bpm).
- ``openmhc`` and ``wesad-native`` read the upstream TimeNet datasets
  ``openmhc/openmhc-daily`` (or its subset ``openmhc/openmhc-xs-daily``) and
  ``wesad/wesad``, which keep the native rates and source units, and prepare them as TimeCap's own loaders do
  (``integrations/timenet/prepare.py``) before the same extractors run.
- ``generic`` works on any dataset: one channel per signal of the first
  record, statistical captions and trend captions. Spike, semantic and
  cross-channel captions need channel-specific settings, so they come only
  with a dataset profile.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from annotator import Annotator
from extractors import ChannelConfig


@dataclass(frozen=True)
class Profile:
    description: str
    config: Callable[[object], ChannelConfig]
    """Builds the channel config, given the open parent ``TimeFReader``."""
    annotator: Callable[[ChannelConfig], Annotator]
    window_samples: int | None
    """Default window length in samples, or ``None`` to caption each record whole."""
    windows: Callable | None = None
    """Turns a record into windows itself, when the dataset needs TimeCap's preparation first."""


def _mhc_daily_config(_reader) -> ChannelConfig:
    from mhc.constants import MHC_CHANNEL_CONFIG
    return MHC_CHANNEL_CONFIG


def _mhc_weekly_config(_reader) -> ChannelConfig:
    from mhc_weekly.constants import WEEKLY_CHANNEL_CONFIG
    return WEEKLY_CHANNEL_CONFIG


def _wesad_config(_reader) -> ChannelConfig:
    from wesad.constants import WESAD_CHANNEL_CONFIG
    return WESAD_CHANNEL_CONFIG


def _mhc_annotator(config: ChannelConfig) -> Annotator:
    from mhc.annotator import build_annotator
    return build_annotator(config)


def _wesad_annotator(config: ChannelConfig) -> Annotator:
    from wesad.annotator import build_annotator
    return build_annotator(config)


def _openmhc_windows(record, config, *, dataset_id):
    from integrations.timenet.prepare import openmhc_windows
    return openmhc_windows(record, config, dataset_id=dataset_id)


def _wesad_native_windows(record, config, *, dataset_id):
    from integrations.timenet.prepare import wesad_windows
    return wesad_windows(record, config, dataset_id=dataset_id)


def generic_config(reader) -> ChannelConfig:
    """A channel config from the signals of the parent's first record."""
    from timenet.reader import LoadPlan

    from detectors.trend import TrendDetector
    from integrations.timenet.source import PERIOD_US

    record = next(iter(reader.iter_records(with_annotations=False, load=LoadPlan.ALL_LAZY)), None)
    if record is None:
        raise ValueError("the dataset has no records")
    signals = list(record.signals)
    periods = {int(s.time_axis.period_us) for s in signals if hasattr(s.time_axis, "period_us")}
    units = {period: unit for unit, period in PERIOD_US.items()}
    if len(periods) != 1 or next(iter(periods)) not in units:
        raise ValueError(
            f"the generic profile needs one sampling period of a second, minute or hour; found {sorted(periods)} us"
        )
    continuous = frozenset(s.name for s in signals if s.spec.dtype != "bool")
    return ChannelConfig(
        names=[s.name for s in signals],
        meta={s.name: (s.spec.name or s.name, str(s.spec.unit_value or ""), 1) for s in signals},
        continuous=continuous,
        detectors={name: [TrendDetector()] for name in continuous},
        time_unit=units[periods.pop()],
    )


def _generic_annotator(config: ChannelConfig) -> Annotator:
    from extractors.statistical import StatisticalExtractor
    from extractors.structural import StructuralExtractor
    return Annotator([StatisticalExtractor(config), StructuralExtractor(config)])


PROFILES: dict[str, Profile] = {
    "mhc-daily": Profile("MyHeartCounts days: 19 channels, one sample per minute, 1440-sample windows.",
                         _mhc_daily_config, _mhc_annotator, 1440),
    "mhc-weekly": Profile("MyHeartCounts weeks: 19 channels, one sample per hour, 168-sample windows.",
                          _mhc_weekly_config, _mhc_annotator, 168),
    "wesad": Profile("WESAD sessions at one sample per second, captioned whole.",
                     _wesad_config, _wesad_annotator, None),
    "openmhc": Profile("openmhc/openmhc-daily or -xs-daily from TimeNet: cleaned like MHC days, one window per day.",
                       _mhc_daily_config, _mhc_annotator, 1440, _openmhc_windows),
    "wesad-native": Profile("wesad/wesad from TimeNet: native signals binned to 1 Hz like the raw pickle path.",
                            _wesad_config, _wesad_annotator, None, _wesad_native_windows),
    "generic": Profile("Any dataset: statistical and trend captions on every signal, records captioned whole.",
                       generic_config, _generic_annotator, None),
}
