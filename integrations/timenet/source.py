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
name, or from the signal its ``ChannelSource`` names; a record without that
signal gets an all-missing channel.

The config's ``time_unit`` sets the grid the captions are made on, because
captions name positions in that unit: ``minutes`` means one sample per minute,
and a step such as ``10 milliseconds`` or ``15 minutes`` means one sample per
step (captions then still count in the unit: "at millisecond 4350"). The units
are ``milliseconds``, ``seconds``, ``minutes``, ``hours`` and ``days``
(``grid_period_us``; ``choose_grid`` picks one for given signals).

Signals of any sampling rate are resampled to that grid by aggregating the
samples that fall into each grid sample, ignoring missing samples: ``mean``,
``sum``, ``min``, ``max``, ``abs_mean`` or ``std``. When the grid is a whole
number of signal periods this is a plain reshape (``resample``); otherwise,
for example 256 Hz or 360 Hz on a grid of 10 ms, each sample goes into the grid
sample its time falls in. ``abs_mean`` is the mean absolute value, a rough
amplitude for waves centred on zero, such as breathing or pulse waves
(TimeCap's WESAD pipeline treats respiration and BVP this way). ``std`` is the
spread within each grid sample (the RMS around its mean), which shows bursts
of activity in a fast signal whatever its baseline, such as eye movements in
EOG or vibration in acceleration. Booleans
default to ``max`` (on if on at any time in the bin); other signals need
their method set in a ``ChannelSource``, because the right one depends on
the signal (``sum`` for step counts, ``mean`` for heart rate).
Several channels can be derived from one signal, for example the hourly mean
and maximum of a heart rate sampled every second.

A signal on an irregular time axis (TimeNet stores only the timestamps that
exist, for example minute rows with some rows missing) is put on the grid by
timestamp: each value goes into the grid sample its time falls in, counted
from the signal's first timestamp, and grid samples without a value are
missing. So a minute signal with missing rows becomes a regular minute
channel with missing values. A timestamp between grid points goes into the
grid sample it falls in, as finer regular signals do. When several values
fall into one grid sample they are aggregated like a finer signal, so a
non-boolean signal then needs its method.

Requirements on the signals, checked per record:

- They sit on a regular time axis no coarser than the grid, or on an
  irregular one, and all start at the same time. After resampling they must
  have the same length.
- Their values are in the units the config expects, with missing samples
  stored as nulls. Dataset-specific cleaning (unit conversion, placeholder
  zeros) belongs in the connector that builds the TimeNet dataset.

Booleans are read as 0.0/1.0, and nulls as NaN.
"""
from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from extractors import ChannelConfig
from timef.schema import Recording
from transformer import channel_has_data, channel_variance

# Sampling period of one TimeCap sample index, by ChannelConfig.time_unit (the
# units of TimeCap's own pipelines).
PERIOD_US = {
    "seconds": 1_000_000,
    "minutes": 60_000_000,
    "hours": 3_600_000_000,
}

# Every unit a grid can count in, from the finest.
UNIT_US = {
    "milliseconds": 1_000,
    **PERIOD_US,
    "days": 86_400_000_000,
}

# Steps choose_grid uses per unit, so grids stay readable (10 ms, 15 minutes, 6 hours).
NICE_STEPS = {
    "milliseconds": (1, 2, 4, 5, 10, 20, 25, 50, 100, 200, 250, 500),
    "seconds": (1, 2, 5, 10, 15, 20, 30),
    "minutes": (1, 2, 5, 10, 15, 20, 30),
    "hours": (1, 2, 3, 4, 6, 12),
    "days": (1, 2, 7),
}

RESAMPLE_METHODS = ("mean", "sum", "min", "max", "abs_mean", "std")


def parse_grid(time_unit: str) -> tuple[str, int]:
    """``"minutes"`` -> ``("minutes", 1)``, ``"10 milliseconds"`` -> ``("milliseconds", 10)``."""
    parts = time_unit.split()
    step, unit = (1, parts[0]) if len(parts) == 1 else (parts[0], parts[1]) if len(parts) == 2 else (None, None)
    unit = unit if unit is None or unit.endswith("s") else f"{unit}s"
    try:
        step = int(step)
    except (TypeError, ValueError):
        step = 0
    if unit not in UNIT_US or step < 1:
        raise ValueError(f"cannot read time_unit={time_unit!r}: use a unit ({', '.join(UNIT_US)}), "
                         "optionally after a whole step, such as '10 milliseconds'")
    return unit, step


def grid_period_us(time_unit: str) -> int:
    """Microseconds between grid samples for a ``time_unit`` such as ``"minutes"`` or ``"10 milliseconds"``."""
    unit, step = parse_grid(time_unit)
    return UNIT_US[unit] * step


def grid_name(unit: str, step: int) -> str:
    """The ``time_unit`` string for a grid: ``"minutes"``, or ``"10 milliseconds"``."""
    return unit if step == 1 else f"{step} {unit}"


def choose_grid(slowest_period_us: float, duration_us: float | None = None, max_samples: int = 1440) -> str:
    """The finest readable grid no finer than the slowest signal, with at most ``max_samples`` per ``duration_us``.

    ``max_samples`` keeps windows to a size the detectors handle well (1440 is
    a day in minutes, as in TimeCap's daily captions). Returns a ``time_unit``
    such as ``"minutes"`` or ``"20 milliseconds"``.
    """
    floor = max(float(slowest_period_us), 0.0)
    if duration_us:
        floor = max(floor, float(duration_us) / max_samples)
    for unit, size in UNIT_US.items():
        for step in NICE_STEPS[unit]:
            if size * step >= floor:
                return grid_name(unit, step)
    days = int(-(-floor // UNIT_US["days"]))
    return grid_name("days", days)


@dataclass(frozen=True)
class ChannelSource:
    """Where a channel's values come from, and how to resample them to the grid."""

    signal: str
    """Name of the record's signal."""
    method: str | None = None
    """One of ``RESAMPLE_METHODS``. Needed only when a non-boolean signal is resampled."""

    def __post_init__(self):
        if self.method is not None and self.method not in RESAMPLE_METHODS:
            raise ValueError(f"unknown resample method {self.method!r}; use one of {RESAMPLE_METHODS}")


def resample(values: np.ndarray, factor: int, method: str) -> np.ndarray:
    """Aggregate every ``factor`` consecutive samples of ``values`` into one, ignoring NaN.

    A bin with no finite sample is NaN. Trailing samples that do not fill a
    bin are dropped.
    """
    if method == "abs_mean":
        values = np.abs(values)
    if factor == 1:
        return np.where(np.isnan(values), np.nan, 0).astype(np.float32) if method == "std" else values
    bins = values[: len(values) // factor * factor].reshape(-1, factor)
    empty = np.isnan(bins).all(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN bins, set to NaN below
        if method == "sum":
            out = np.nansum(bins, axis=1)
        else:
            out = {"mean": np.nanmean, "abs_mean": np.nanmean, "min": np.nanmin, "max": np.nanmax,
                   "std": np.nanstd}[method](bins, axis=1)
    out = out.astype(np.float32, copy=False)
    out[empty] = np.nan
    return out


@dataclass(frozen=True)
class Window:
    """One captioned unit: a window of a parent record, as a TimeCap recording."""

    record_id: int
    """The record's ID in the parent dataset."""
    start_us: int
    """Time of the window's first sample on the record's timeline."""
    period_us: int
    recording: Recording
    level: str | None = None
    """Name of the caption level the window belongs to, if the profile has levels."""
    signal_names: tuple[str, ...] = ()
    """The record signal each channel of the recording comes from, in channel order."""


def iter_windows(reader, config: ChannelConfig, *, dataset_id: str, window_samples: int | None = None,
                 max_records: int | None = None, skipped: Counter | None = None,
                 sources: Mapping[str, ChannelSource] | None = None, level: str | None = None,
                 record_ids: Iterable[int] | None = None) -> Iterator[Window]:
    """Yield the windows of every record of ``reader`` (a ``timenet.reader.TimeFReader``).

    ``sources`` maps channel names to the signal they come from and how to
    resample it; channels not in it come from the signal of the same name.
    ``level`` names the caption level: it is stored on each window and added
    to the ``row_id`` (``<record>:<level>:<start>``), so windows of different
    levels never share a seed or a key.

    ``record_ids`` limits the records to read (in that order); ``max_records``
    then caps how many of them are used.

    ``skipped`` counts what was left out: records without any channel of the
    config (``no_channels``), trailing samples that do not fill a resampling
    bin (``partial_bin_samples``) or a window (``partial_window_samples``).
    """
    from timenet.reader import LoadPlan

    grid_period = grid_period_us(config.time_unit)
    sources = {name: (sources or {}).get(name, ChannelSource(name)) for name in config.names}
    skipped = Counter() if skipped is None else skipped
    records = reader.iter_records(None if record_ids is None else list(record_ids),
                                  with_annotations=False, load=LoadPlan.ALL_EAGER)
    for n, record in enumerate(records):
        if max_records is not None and n >= max_records:
            break
        by_name = {signal.name: signal for signal in record.signals}
        signals = [by_name.get(sources[name].signal) for name in config.names]
        if not any(signal is not None for signal in signals):
            skipped["no_channels"] += 1
            continue
        start_us, channels = _on_grid(record.id, config.names, signals, sources, grid_period, skipped)
        n_values = len(next(iter(channels.values())))
        values = np.full((len(signals), n_values), np.nan, dtype=np.float32)
        for idx, channel in channels.items():
            values[idx] = channel

        size = n_values if window_samples is None else window_samples
        n_windows = n_values // size
        skipped["partial_window_samples"] += n_values - n_windows * size
        base_id = str(record.metadata.get("row_id") or f"{dataset_id}:{record.id}")
        if level is not None:
            base_id = f"{base_id}:{level}"
        for w in range(n_windows):
            row_id = base_id if size == n_values else f"{base_id}:{w * size}"
            yield Window(
                record_id=record.id,
                start_us=start_us + w * size * grid_period,
                period_us=grid_period,
                recording=_recording(row_id, record.metadata, values[:, w * size:(w + 1) * size], config, signals),
                level=level,
                signal_names=tuple(sources[name].signal for name in config.names),
            )


def _on_grid(record_id: int, names, signals, sources: Mapping[str, ChannelSource], grid_period: int,
             skipped: Counter) -> tuple[int, dict[int, np.ndarray]]:
    """The record's channels resampled to the grid, by channel index, and their common start."""
    from fractions import Fraction

    from timenet.dataset import IrregularAxis, RegularAxis

    starts, channels = set(), {}
    for idx, (name, signal) in enumerate(zip(names, signals)):
        if signal is None:
            continue
        axis = signal.time_axis
        method = sources[name].method
        if isinstance(axis, IrregularAxis):
            offsets = np.asarray(signal.time_offsets_us(), dtype=np.int64)
            if len(offsets) == 0:
                raise ValueError(f"record {record_id}: signal {signal.name!r} has no values")
            start = int(offsets[0])
            bins = (offsets - start) // grid_period  # timestamps are sorted, so bins are too
            channels[idx] = _binned(record_id, name, signal, signal_values(signal), bins, int(bins[-1]) + 1,
                                    method, grid_period)
            starts.add(start)
            continue
        if not isinstance(axis, RegularAxis):
            raise ValueError(f"record {record_id}: signal {signal.name!r} has no time axis, only an order of values")
        period = Fraction(axis.period_us)
        if period > grid_period:
            raise ValueError(
                f"record {record_id}: signal {signal.name!r} is sampled every {float(period):g} us, more coarsely "
                f"than the grid's {grid_period} us; use a grid at least as coarse as the signal"
            )
        ratio = grid_period / period
        values = signal_values(signal)
        if ratio.denominator == 1:  # whole bins of samples
            factor = int(ratio)
            if factor > 1 and method is None:
                method = _default_method(record_id, name, signal, grid_period)
            skipped["partial_bin_samples"] += len(values) % factor
            channels[idx] = resample(values, factor, method or "mean")
        else:  # e.g. 256 Hz on a 10 ms grid: each sample into the grid sample its time falls in
            numerator, denominator = period.numerator, period.denominator * grid_period
            bins = np.arange(len(values), dtype=np.int64) * numerator // denominator
            n_bins = len(values) * numerator // denominator  # grid samples the signal covers fully
            keep = bins < n_bins
            skipped["partial_bin_samples"] += int((~keep).sum())
            channels[idx] = _binned(record_id, name, signal, values[keep], bins[keep], n_bins,
                                    method or _default_method(record_id, name, signal, grid_period), grid_period)
        starts.add(signal.span_us[0])
    lengths = {len(values) for values in channels.values()}
    if len(starts) != 1 or len(lengths) != 1:
        raise ValueError(
            f"record {record_id}: signals differ in start or in length on the grid "
            f"(starts {sorted(starts)} us, lengths {sorted(lengths)})"
        )
    return starts.pop(), channels


def _default_method(record_id: int, name: str, signal, grid_period: int) -> str:
    """``max`` for booleans; other signals that are aggregated need their method set."""
    if signal.spec.dtype != "bool":
        raise ValueError(
            f"record {record_id}: channel {name!r} aggregates several values of signal {signal.name!r} into "
            f"one grid sample of {grid_period} us; set its method ({', '.join(RESAMPLE_METHODS)}) in a ChannelSource"
        )
    return "max"


def _binned(record_id: int, name: str, signal, values: np.ndarray, bins: np.ndarray, n_bins: int,
            method: str | None, grid_period: int) -> np.ndarray:
    """``values`` aggregated by their grid sample ``bins`` (sorted) into ``n_bins`` grid samples.

    Grid samples without a value are NaN. Without ``method`` every grid sample
    may hold at most one value (booleans default to ``max``).
    """
    out = np.full(n_bins, np.nan, dtype=np.float32)
    if len(values) == 0:
        return out
    occupied, first = np.unique(bins, return_index=True)
    if method is None and len(occupied) < len(bins):
        method = _default_method(record_id, name, signal, grid_period)
    if method is None:
        out[bins] = values
        return out
    if method == "abs_mean":
        values = np.abs(values)
    finite = ~np.isnan(values)
    if method in ("min", "max"):
        reduced = (np.fmin if method == "min" else np.fmax).reduceat(values, first)  # fmin/fmax skip NaN
    else:
        clean = np.where(finite, values, 0).astype(np.float64)
        total = np.add.reduceat(clean, first)
        count = np.add.reduceat(finite.astype(np.int64), first)
        with np.errstate(invalid="ignore", divide="ignore"):
            if method == "sum":
                reduced = total
            elif method == "std":
                mean = total / count
                reduced = np.sqrt(np.maximum(np.add.reduceat(clean ** 2, first) / count - mean ** 2, 0))
            else:
                reduced = total / count
        reduced[count == 0] = np.nan
    out[occupied] = reduced
    return out


def signal_values(signal) -> np.ndarray:
    """A signal's values as float32, with NaN for nulls and 0.0/1.0 for booleans."""
    import pyarrow as pa

    values = signal.to_arrow()
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    if pa.types.is_boolean(values.type):
        values = values.cast(pa.float32())
    return values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)


def _recording(row_id: str, metadata, values: np.ndarray, config: ChannelConfig, signals) -> Recording:
    units = []
    for name, signal in zip(config.names, signals):
        unit = config.meta[name][1] if name in config.meta else None
        if unit is None and signal is not None and signal.spec.unit_value is not None:
            unit = str(signal.spec.unit_value)
        units.append(unit)
    return Recording(
        row_id=row_id,
        user_id=str(metadata.get("user_id", "")),
        date=str(metadata.get("date", "")),
        values=np.ascontiguousarray(values),
        channel_names=tuple(config.names),
        display_names=tuple(config.display_name(name) for name in config.names),
        units=tuple(units),
        has_any_data=channel_has_data(values),
        channel_variance=channel_variance(values),
    )
