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
- ``generic`` works on any dataset: one channel per signal of the first
  record, statistical captions and trend captions. Spike, semantic and
  cross-channel captions need channel-specific settings, so they come only
  with a dataset profile.

A profile can caption on several levels, each with its own channels, grid
(the config's ``time_unit``), extractors and window length: for example heart
rate spikes per second in one-hour windows, and step spikes per hour in
one-day windows. Each level is an independent pass over the records, and
finer signals are resampled to the level's grid (see ``source``). A level can
also derive channels from finer signals (the hourly mean and maximum heart
rate), so captions that compare channels work on the coarser grid. Captions
of every level go into the same child dataset; their ``row_id`` and their
``timecap_level`` metadata name the level.

Profiles outside this module are loaded with ``load_profile("file.py:NAME")``
or ``load_profile("package.module:NAME")``; see
``integrations/timenet/examples/heart_rate_steps.py``.
"""
from __future__ import annotations

import importlib
import importlib.util
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from annotator import Annotator
from extractors import ChannelConfig
from integrations.timenet.source import ChannelSource, Window, iter_windows


@dataclass(frozen=True)
class Level:
    """One captioning pass: channels on one grid, their extractors and the window length."""

    config: Callable[[object], ChannelConfig]
    """Builds the channel config, given the open parent ``TimeFReader``. Its
    ``time_unit`` is the level's grid."""
    annotator: Callable[[ChannelConfig], Annotator]
    window_samples: int | None = None
    """Default window length in samples, or ``None`` to caption each record whole."""
    name: str | None = None
    """Added to each ``row_id`` and stored with each caption. Required when a
    profile has more than one level."""
    sources: Mapping[str, ChannelSource] = field(default_factory=dict)
    """Signal and resample method of channels that are not simply the signal of the same name."""


@dataclass(frozen=True)
class Profile:
    description: str
    levels: tuple[Level, ...]

    def __post_init__(self):
        if not self.levels:
            raise ValueError("a profile needs at least one level")
        names = [level.name for level in self.levels]
        if len(names) > 1 and (None in names or len(set(names)) != len(names)):
            raise ValueError(f"the levels of a profile with several levels need distinct names, got {names}")


_TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
TEMPLATES_BY_TIME_UNIT = {
    "seconds": _TEMPLATES_DIR / "templates_wesad.json",
    "minutes": _TEMPLATES_DIR / "templates.json",
    "hours": _TEMPLATES_DIR / "templates_hourly.json",
}
"""Caption templates whose statistical and structural captions name positions in each time unit."""


def templates_for(time_unit: str) -> Path:
    """The caption templates to use on a grid of ``time_unit``, so captions say "hours" on an hourly grid."""
    if time_unit not in TEMPLATES_BY_TIME_UNIT:
        raise ValueError(f"no caption templates for time_unit={time_unit!r}; use one of {sorted(TEMPLATES_BY_TIME_UNIT)}")
    return TEMPLATES_BY_TIME_UNIT[time_unit]


def caption_windows(reader, profile: Profile, *, dataset_id: str, window_samples: int | None = None,
                    max_records: int | None = None, skipped: Counter | None = None,
                    record_ids: Iterable[int] | None = None) -> Iterator[Window]:
    """Caption the records of ``reader`` on every level of ``profile``, one level after the other.

    ``window_samples`` overrides the window length of a single-level profile.
    ``record_ids`` limits the records to caption.
    """
    if window_samples is not None and len(profile.levels) > 1:
        raise ValueError("window_samples can only override the window of a single-level profile")
    for level in profile.levels:
        config = level.config(reader)
        annotator = level.annotator(config)
        for window in iter_windows(reader, config, dataset_id=dataset_id,
                                   window_samples=window_samples or level.window_samples,
                                   max_records=max_records, skipped=skipped,
                                   sources=level.sources, level=level.name,
                                   record_ids=None if record_ids is None else list(record_ids)):
            window.recording.annotations.extend(annotator.annotate(window.recording))
            yield window


def load_profile(spec: str) -> Profile:
    """A built-in profile by name, or ``path/to/file.py:NAME`` or ``package.module:NAME``."""
    if spec in PROFILES:
        return PROFILES[spec]
    target, sep, attr = spec.rpartition(":")
    if not sep:
        raise ValueError(f"unknown profile {spec!r}; use one of {sorted(PROFILES)} or <file.py|module>:<NAME>")
    if target.endswith(".py"):
        path = Path(target).resolve()
        module_spec = importlib.util.spec_from_file_location(f"timecap_profile_{path.stem}", path)
        if module_spec is None or not path.is_file():
            raise ValueError(f"no profile file at {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    profile = getattr(module, attr, None)
    if not isinstance(profile, Profile):
        raise ValueError(f"{spec!r} is not a Profile")
    return profile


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
    if not periods:  # irregular timestamps only: use their usual spacing
        import numpy as np
        periods = {int(np.median(np.diff(s.time_offsets_us()))) for s in signals
                   if s.span_us is not None and s.n_values > 1}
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
        time_unit=(time_unit := units[periods.pop()]),
        templates_path=templates_for(time_unit),
    )


def _generic_annotator(config: ChannelConfig) -> Annotator:
    from extractors.statistical import StatisticalExtractor
    from extractors.structural import StructuralExtractor
    return Annotator([StatisticalExtractor(config), StructuralExtractor(config)])


PROFILES: dict[str, Profile] = {
    "mhc-daily": Profile("MyHeartCounts days: 19 channels, one sample per minute, 1440-sample windows.",
                         (Level(_mhc_daily_config, _mhc_annotator, 1440),)),
    "mhc-weekly": Profile("MyHeartCounts weeks: 19 channels, one sample per hour, 168-sample windows.",
                          (Level(_mhc_weekly_config, _mhc_annotator, 168),)),
    "wesad": Profile("WESAD sessions at one sample per second, captioned whole.",
                     (Level(_wesad_config, _wesad_annotator),)),
    "generic": Profile("Any dataset: statistical and trend captions on every signal, records captioned whole.",
                       (Level(generic_config, _generic_annotator),)),
}
