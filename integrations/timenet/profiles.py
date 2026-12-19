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
- ``generic`` works on any dataset at any sampling rate: one channel per
  signal of the first record, with statistical, trend and spike captions.
  It picks the grid itself (``choose_grid``): the finest readable grid no
  finer than the slowest signal, with at most 1440 samples per record, so a
  day of minute data stays on minutes and ten seconds of 250 Hz ECG goes on a
  grid of 10 ms. Faster signals are averaged to the grid, and a signal at
  least ten times faster than the grid also gets a channel for its spread
  within each grid sample (``std``), so bursts of a wave are not averaged
  away. Spikes are found in robust standard deviations of each window
  (``RobustSpikeDetector``), so one setting fits every unit. Long records
  are also captioned per day (minute grid), per 30 days (hour grid) and per
  365 days (day grid) once they hold at least two such windows
  (``generic_levels``), so a year of data gets captions at every scale. Semantic and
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
    sources: Mapping[str, ChannelSource] | Callable[[ChannelConfig], Mapping[str, ChannelSource]] = \
        field(default_factory=dict)
    """Signal and resample method of channels that are not simply the signal
    of the same name, or a function that gives them for the level's config."""


@dataclass(frozen=True)
class Profile:
    description: str
    levels: tuple[Level, ...]
    auto_levels: Callable[[object], tuple[Level, ...]] | None = None
    """Builds the levels from the open parent ``TimeFReader`` instead, for
    example from how long its records are. ``levels`` is then used only when a
    window length is given by hand."""

    def __post_init__(self):
        _check_levels(self.levels)

    def levels_for(self, reader) -> tuple[Level, ...]:
        """The levels to caption ``reader`` with."""
        if self.auto_levels is None:
            return self.levels
        levels = tuple(self.auto_levels(reader))
        _check_levels(levels)
        return levels


def _check_levels(levels: tuple[Level, ...]) -> None:
    if not levels:
        raise ValueError("a profile needs at least one level")
    names = [level.name for level in levels]
    if len(names) > 1 and (None in names or len(set(names)) != len(names)):
        raise ValueError(f"the levels of a profile with several levels need distinct names, got {names}")


_TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
TEMPLATES_BY_TIME_UNIT = {
    "milliseconds": _TEMPLATES_DIR / "templates_milliseconds.json",
    "seconds": _TEMPLATES_DIR / "templates_wesad.json",
    "minutes": _TEMPLATES_DIR / "templates.json",
    "hours": _TEMPLATES_DIR / "templates_hourly.json",
    "days": _TEMPLATES_DIR / "templates_daily.json",
}
"""Caption templates whose statistical and structural captions name positions in each time unit.
The millisecond and day templates are the second and hour templates with the unit renamed."""


def templates_for(time_unit: str) -> Path:
    """The caption templates to use on a grid of ``time_unit``, so captions say "hours" on an hourly grid.

    A grid with a step (``10 milliseconds``) uses the templates of its unit.
    """
    from integrations.timenet.source import parse_grid

    return TEMPLATES_BY_TIME_UNIT[parse_grid(time_unit)[0]]


def _with_step(config: ChannelConfig, annotator: Annotator) -> ChannelConfig:
    """``config`` with every detector naming positions in the grid's unit, for a grid with a step."""
    from dataclasses import replace

    from integrations.timenet.detectors import StepScaled
    from integrations.timenet.source import parse_grid

    from extractors.statistical import StatisticalExtractor
    from extractors.structural import StructuralExtractor

    unit, step = parse_grid(config.time_unit)
    if step == 1:
        return config
    other = sorted({type(e).__name__ for e in annotator.extractors}
                   - {StatisticalExtractor.__name__, StructuralExtractor.__name__})
    if other or any(type(e) not in (StatisticalExtractor, StructuralExtractor) for e in annotator.extractors):
        raise ValueError(
            f"a grid of {config.time_unit!r} names positions in {unit}, which only TimeCap's StatisticalExtractor "
            f"and StructuralExtractor support; use a grid of one {unit[:-1]} or leave out {', '.join(other)}"
        )
    return replace(config, detectors={name: [StepScaled(d, step) for d in detectors]
                                      for name, detectors in config.detectors.items()})


def caption_windows(reader, profile: Profile, *, dataset_id: str, window_samples: int | None = None,
                    max_records: int | None = None, skipped: Counter | None = None,
                    record_ids: Iterable[int] | None = None) -> Iterator[Window]:
    """Caption the records of ``reader`` on every level of ``profile``, one level after the other.

    ``window_samples`` overrides the window length of a single-level profile
    (for a profile that picks its levels, of its one default level).
    ``record_ids`` limits the records to caption.
    """
    if window_samples is not None and len(profile.levels) > 1:
        raise ValueError("window_samples can only override the window of a single-level profile")
    levels = profile.levels if window_samples is not None else profile.levels_for(reader)
    for level in levels:
        config = level.config(reader)
        config = _with_step(config, level.annotator(config))
        annotator = level.annotator(config)
        sources = level.sources(config) if callable(level.sources) else level.sources
        for window in iter_windows(reader, config, dataset_id=dataset_id,
                                   window_samples=window_samples or level.window_samples,
                                   max_records=max_records, skipped=skipped,
                                   sources=sources, level=level.name,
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


SPREAD_SUFFIX = ":spread"
"""Suffix of the generic profile's spread channel of a fast signal."""

SPREAD_MIN_FACTOR = 10
"""A signal this many times faster than the grid also gets a spread channel in the generic profile."""


DAY_US = 86_400_000_000

GENERIC_SCALES = (("day", DAY_US, "minutes"), ("month", 30 * DAY_US, "hours"), ("year", 365 * DAY_US, "days"))
"""Windowed levels the generic profile adds to long records: name, window length and grid.
A month is 30 days and a year 365 days; windows start at the record's first sample."""

MIN_WINDOW_SAMPLES = 24
"""A windowed level of the generic profile needs at least this many grid samples per window."""


def _first_record_timing(reader):
    """Signals with timestamps of the parent's first record, their sampling periods, and the record's duration."""
    from fractions import Fraction

    import numpy as np
    from timenet.reader import LoadPlan

    record = next(iter(reader.iter_records(with_annotations=False, load=LoadPlan.ALL_LAZY)), None)
    if record is None:
        raise ValueError("the dataset has no records")
    signals = [s for s in record.signals if s.span_us is not None]
    if not signals:
        raise ValueError("the generic profile needs signals with timestamps; the first record has none")
    periods = {}
    for s in signals:
        if hasattr(s.time_axis, "period_us"):
            periods[s.name] = Fraction(s.time_axis.period_us)
        elif s.n_values > 1:  # irregular: its usual spacing
            periods[s.name] = Fraction(int(np.median(np.diff(s.time_offsets_us()))))
    if not periods:
        raise ValueError("the generic profile needs a signal with a sampling period or at least two timestamps")
    duration = max(s.span_us[1] for s in signals) - min(s.span_us[0] for s in signals)
    return signals, periods, duration


def generic_config(reader, time_unit: str | None = None) -> ChannelConfig:
    """A channel config from the signals of the parent's first record.

    ``time_unit`` is the grid; by default one chosen for the whole record (``choose_grid``).
    """
    from detectors.trend import TrendDetector
    from integrations.timenet.detectors import RobustSpikeDetector
    from integrations.timenet.source import choose_grid, grid_period_us

    signals, periods, duration = _first_record_timing(reader)
    if time_unit is None:
        time_unit = choose_grid(float(max(periods.values())), duration)
    grid = grid_period_us(time_unit)

    names, meta, continuous = [], {}, set()
    for s in signals:
        display, unit = s.spec.name or s.name, str(s.spec.unit_value or "")
        names.append(s.name)
        meta[s.name] = (display, unit, 1)
        if s.spec.dtype == "bool":
            continue
        continuous.add(s.name)
        if s.name in periods and periods[s.name] * SPREAD_MIN_FACTOR <= grid:
            spread = s.name + SPREAD_SUFFIX
            names.append(spread)
            meta[spread] = (f"spread of {display}", unit, 2)
            continuous.add(spread)
    detectors = {name: [RobustSpikeDetector()] for name in continuous}
    for name in continuous - {n for n in names if n.endswith(SPREAD_SUFFIX)}:
        detectors[name].insert(0, TrendDetector())
    return ChannelConfig(
        names=names,
        meta=meta,
        continuous=frozenset(continuous),
        detectors=detectors,
        time_unit=time_unit,
        templates_path=templates_for(time_unit),
    )


def _generic_sources(config: ChannelConfig) -> dict[str, ChannelSource]:
    """Continuous signals are averaged to the grid, spread channels take the spread; booleans default to max."""
    sources = {}
    for name in config.continuous:
        if name.endswith(SPREAD_SUFFIX):
            sources[name] = ChannelSource(name[: -len(SPREAD_SUFFIX)], "std")
        else:
            sources[name] = ChannelSource(name, "mean")
    return sources


def _generic_annotator(config: ChannelConfig) -> Annotator:
    from extractors.statistical import StatisticalExtractor
    from extractors.structural import StructuralExtractor
    return Annotator([StatisticalExtractor(config), StructuralExtractor(config)])


def generic_levels(reader) -> tuple[Level, ...]:
    """The generic profile's levels, from the parent's first record.

    Every record is captioned whole (level ``record``). A record at least two
    days long is also captioned per day on a minute grid, one at least two
    months long per 30 days on an hour grid, and one at least two years long
    per 365 days on a day grid (``GENERIC_SCALES``). A signal slower than such
    a grid moves the level to a coarser one, and a level is left out when its
    windows would hold fewer than ``MIN_WINDOW_SAMPLES`` samples. A record
    shorter than two days gets the whole-record level alone, without a name.
    """
    from functools import partial

    from integrations.timenet.source import choose_grid, grid_period_us

    _, periods, duration = _first_record_timing(reader)
    slowest = float(max(periods.values()))
    levels = []
    for name, span_us, unit in GENERIC_SCALES:
        if duration < 2 * span_us:
            continue
        time_unit = unit if grid_period_us(unit) >= slowest else choose_grid(slowest)
        window = span_us // grid_period_us(time_unit)
        if window < MIN_WINDOW_SAMPLES:
            continue
        levels.append(Level(partial(generic_config, time_unit=time_unit), _generic_annotator,
                            window_samples=window, name=name, sources=_generic_sources))
    whole = Level(generic_config, _generic_annotator, sources=_generic_sources, name="record" if levels else None)
    return (*levels, whole)


PROFILES: dict[str, Profile] = {
    "mhc-daily": Profile("MyHeartCounts days: 19 channels, one sample per minute, 1440-sample windows.",
                         (Level(_mhc_daily_config, _mhc_annotator, 1440),)),
    "mhc-weekly": Profile("MyHeartCounts weeks: 19 channels, one sample per hour, 168-sample windows.",
                          (Level(_mhc_weekly_config, _mhc_annotator, 168),)),
    "wesad": Profile("WESAD sessions at one sample per second, captioned whole.",
                     (Level(_wesad_config, _wesad_annotator),)),
    "generic": Profile("Any dataset at any sampling rate: statistical, trend and spike captions on every signal, "
                       "on a grid it picks. Records are captioned whole, and long ones also per day, "
                       "30 days and 365 days.",
                       (Level(generic_config, _generic_annotator, sources=_generic_sources),),
                       auto_levels=generic_levels),
}
