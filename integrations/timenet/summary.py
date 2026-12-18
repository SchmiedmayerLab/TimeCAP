#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Summarize the signals of a TimeNet dataset, as a starting point for a caption profile.

For each signal name in a sample of records: dtype, unit, sampling period,
how often it is present, missing and zero fractions, and value percentiles.
Each signal gets a ``kind`` and a starting suggestion for caption families
and detector settings:

- ``event``: booleans or 0/1 values (a state that is on or off). Semantic
  captions ("walking from 30 to 45"); ``max`` when resampled.
- ``count``: non-negative and mostly zero: whole numbers with at least 30%
  zeros (steps, flights), or any amounts with at least 90% zeros (grams of
  carbohydrate at logged meals, insulin doses). Statistical captions and
  spikes above a height; ``sum`` when resampled.
- ``continuous``: anything else (heart rate, temperature). Statistical,
  trend and spike captions; ``mean`` when resampled.
- ``constant``: a single value; nothing to caption.
- ``waveform``: sampled faster than once a second, with at least 5% of its
  variation within a second (a breathing or pulse wave, ECG, acceleration).
  On a grid of one second or coarser a plain mean would average the wave
  away, so the suggestion is ``abs_mean``: the mean absolute value, a rough
  amplitude, as TimeCap's WESAD pipeline does for respiration and BVP. That needs a
  wave centred on zero; for one that is not, the suggestion is ``std``, the
  spread within each grid step. A grid fine enough to keep the wave (the
  suggested grid of a short record) is the other choice.

Flags that warn about signals that need care:

- ``scaled_0_1``: the signal has no unit and all its values lie between 0 and
  1 while covering most of that range, so it was probably rescaled (min-max
  normalized). Values have no physical meaning, and thresholds may not mean
  the same between records or subjects.
- ``scaled_per_record``: in at least 90% of the sampled records the signal
  spans exactly 0 to 1, i.e. it was rescaled per record. Values cannot be
  compared between records at all, so absolute thresholds (a spike height,
  a pause level) mean something different in every record.
- ``within_second_share``: for signals faster than 1 Hz, the share of their
  variation within a second, which a one-second grid removes.

The suggestions are only starting points: the thresholds come from the
sampled values, and the person who knows the data decides. A spike
prominence is suggested twice, as three robust standard deviations: within a
record (the median over records), and across all sampled values. When
records differ a lot (people with and without diabetes, different devices)
the across-records value is inflated and the within-record one is the better
start; when records are short and mostly flat, the within-record value is too
small and the across-records one is the better start.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from integrations.timenet.source import PERIOD_US, choose_grid, signal_values

_MAX_VALUES = 500_000  # values kept per signal for percentiles
WAVEFORM_WITHIN_SECOND_SHARE = 0.05  # breathing waves have 0.1-0.3, pulse waves 0.6-0.9, slow signals < 0.001


def describe_period(period_us: int) -> str:
    """``60000000`` -> ``"1 minute"``, ``10000`` -> ``"10 ms (100 Hz)"``."""
    for unit, size in sorted(PERIOD_US.items(), key=lambda item: -item[1]):
        if period_us % size == 0:
            n = period_us // size
            return f"{n} {unit[:-1]}" + ("s" if n != 1 else "")
    rate = f"{1_000_000 / period_us:g} Hz"
    return f"{period_us / 1000:g} ms ({rate})" if period_us % 1000 == 0 else f"{period_us} us ({rate})"


def within_second_share(values: np.ndarray, samples_per_second: int) -> float:
    """Share of the variance of ``values`` that is within one-second bins (what a one-second mean removes)."""
    n = len(values) // samples_per_second * samples_per_second
    if n < 2 * samples_per_second:
        return 0.0
    bins = values[:n].reshape(-1, samples_per_second)
    total = float(np.nanvar(bins))
    if not np.isfinite(total) or total <= 0:
        return 0.0
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(np.nanvar(bins, axis=1)) / total)


def summarize(reader, *, max_records: int = 50, seed: int = 0) -> dict[str, Any]:
    """A JSON-ready summary of ``reader`` (an open ``TimeFReader``) from up to ``max_records`` records."""
    from timenet.reader import LoadPlan

    ids = list(reader.record_ids())
    rng = np.random.default_rng(seed)
    sample = sorted(rng.choice(len(ids), size=min(max_records, len(ids)), replace=False)) if ids else []
    sample_ids = [ids[i] for i in sample]

    info: dict[str, dict[str, Any]] = defaultdict(lambda: {"periods": set(), "lengths": [], "present": 0,
                                                           "values": [], "n": 0, "missing": 0,
                                                           "unit_range": 0, "within_second": [],
                                                           "record_spread": [], "irregular": 0,
                                                           "spacings": []})
    starts_per_record, durations, slowest = [], [], []
    for record in reader.iter_records(sample_ids, with_annotations=False, load=LoadPlan.ALL_EAGER):
        starts = set()
        spans = [signal.span_us for signal in record.signals if signal.span_us is not None]
        if spans:
            durations.append(max(end for _, end in spans) - min(start for start, _ in spans))
        record_periods = []
        for signal in record.signals:
            entry = info[signal.name]
            entry["present"] += 1
            entry.setdefault("dtype", str(signal.spec.dtype))
            entry.setdefault("unit", None if signal.spec.unit_value is None else str(signal.spec.unit_value))
            entry.setdefault("display_name", signal.spec.name or signal.name)
            axis = signal.time_axis
            period = getattr(axis, "period_us", None)
            entry["periods"].add(None if period is None else (int(period) if period.denominator == 1 else float(period)))
            if period is not None:
                record_periods.append(float(period))
            elif signal.span_us is not None:  # irregular: only the timestamps that exist
                entry["irregular"] += 1
                offsets = np.asarray(signal.time_offsets_us(), dtype=np.int64)
                if len(offsets) > 1:
                    entry["spacings"].append(int(np.median(np.diff(offsets))))
                    record_periods.append(float(entry["spacings"][-1]))
            values = signal_values(signal)
            entry["lengths"].append(len(values))
            entry["n"] += len(values)
            entry["missing"] += int(np.isnan(values).sum())
            finite = values[~np.isnan(values)]
            entry["values"].append(finite)
            if len(finite) >= 10:
                entry["record_spread"].append(_robust_sd(finite))
            if len(finite) and abs(float(finite.min())) < 1e-3 and abs(float(finite.max()) - 1) < 1e-3:
                entry["unit_range"] += 1
            if period is not None and period.denominator == 1 and 0 < int(period) < 1_000_000 \
                    and 1_000_000 % int(period) == 0:
                entry["within_second"].append(within_second_share(values, 1_000_000 // int(period)))
            starts.add(signal.span_us[0])
        starts_per_record.append(len(starts))
        if record_periods:
            slowest.append(max(record_periods))

    signals = {}
    for name, entry in sorted(info.items()):
        values = np.concatenate(entry.pop("values")) if entry["n"] else np.array([], dtype=np.float32)
        if len(values) > _MAX_VALUES:
            values = rng.choice(values, size=_MAX_VALUES, replace=False)
        periods = sorted(p for p in entry["periods"] if p is not None)
        signals[name] = _describe(name, entry, values, periods, len(sample_ids))

    meta = reader.metadata
    return {
        "dataset_id": str(meta.dataset_id),
        "dataset_version": str(meta.dataset_version),
        "name": meta.name,
        "license": meta.license,
        "access": str(meta.access),
        "n_records": len(ids),
        "sampled_records": len(sample_ids),
        "signals_start_together": all(n <= 1 for n in starts_per_record),
        "median_record_duration_us": int(np.median(durations)) if durations else None,
        # Every record's slowest signal must fit the grid, so the slowest of all decides.
        "suggested_grid": choose_grid(max(slowest), float(np.median(durations)) if durations else None)
        if slowest else None,
        "signals": signals,
    }


def _period_text(entry: dict, periods: list) -> str:
    """``"1 minute"``; with irregular records: ``"1 minute; irregular in 10 of 45 records, usually 1 minute apart"``."""
    parts = [describe_period(int(p)) for p in periods if float(p).is_integer()]
    if entry.get("irregular"):
        text = f"irregular in {entry['irregular']} of {entry['present']} records"
        spacing = int(np.median(entry["spacings"])) if entry.get("spacings") else 0
        if spacing > 0:
            text += f", usually {describe_period(spacing)} apart"
        parts.append(text)
    return "; ".join(parts) or "irregular"


def _describe(name: str, entry: dict, values: np.ndarray, periods: list, n_records: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "display_name": entry["display_name"],
        "dtype": entry["dtype"],
        "unit": entry["unit"],
        "periods_us": periods,
        "period": _period_text(entry, periods),
        "irregular_in": round(entry.get("irregular", 0) / max(n_records, 1), 3),
        "present_in": round(entry["present"] / max(n_records, 1), 3),
        "median_length": int(np.median(entry["lengths"])) if entry["lengths"] else 0,
        "missing_fraction": round(entry["missing"] / max(entry["n"], 1), 3),
        "scaled_per_record": entry["present"] > 0 and entry["unit_range"] >= 0.9 * entry["present"],
        "scaled_0_1": False,
    }
    if entry["within_second"]:
        out["within_second_share"] = round(float(np.median(entry["within_second"])), 3)
    if len(values) == 0:
        out.update(kind="constant", note="no values in the sampled records")
        return out
    q = np.percentile(values, [0, 1, 5, 50, 95, 99, 100])
    nonzero = values[values != 0]
    whole = bool(np.all(np.mod(values, 1) == 0))
    out.update(
        zero_fraction=round(float(np.mean(values == 0)), 3),
        whole_numbers=whole,
        percentiles={k: round(float(v), 3) for k, v in zip(("min", "p1", "p5", "p50", "p95", "p99", "max"), q)},
    )
    out["scaled_0_1"] = bool(entry["unit"] is None and entry["dtype"] != "bool" and q[0] >= 0 and q[6] <= 1
                             and q[5] - q[1] >= 0.5)
    mad = float(np.median(np.abs(values - q[3]))) * 1.4826
    distinct = np.unique(values[:10_000])
    if entry["dtype"] == "bool" or set(distinct.tolist()) <= {0.0, 1.0} and len(distinct) == 2:
        kind = "event"
    elif len(distinct) == 1:
        kind = "constant"
    elif out.get("within_second_share", 0) >= WAVEFORM_WITHIN_SECOND_SHARE:
        kind = "waveform"
    elif q[0] >= 0 and (whole and out["zero_fraction"] >= 0.3 or out["zero_fraction"] >= 0.9):
        kind = "count"
    else:
        kind = "continuous"
    out["kind"] = kind
    if kind in ("event", "constant"):  # on/off values span 0 to 1 by nature
        out["scaled_0_1"] = out["scaled_per_record"] = False
    spreads = [s for s in entry["record_spread"] if s > 0]
    within = float(np.median(spreads)) if spreads else mad
    out["suggestion"] = _suggest(kind, q, mad, nonzero, within)
    return out


def _robust_sd(values: np.ndarray) -> float:
    """Median absolute deviation scaled to a standard deviation."""
    return float(np.median(np.abs(values - np.median(values)))) * 1.4826


def _suggest(kind: str, q: np.ndarray, mad: float, nonzero: np.ndarray, within: float) -> dict[str, Any]:
    """``mad``: robust standard deviation of all sampled values; ``within``: the typical one within a record."""
    if kind == "event":
        return {"families": ["semantic"], "group": "activity", "resample": "max"}
    if kind == "constant":
        return {"families": []}
    if kind == "waveform":
        if q[1] < 0 < q[5]:
            return {"families": ["statistical", "structural"], "resample": "abs_mean",
                    "note": "amplitude per grid step (mean absolute value), as for WESAD respiration and BVP"}
        return {"families": ["statistical", "structural"], "resample": "std",
                "note": "not centred on zero, so abs_mean would equal the mean; the spread per grid step (std) "
                        "gives how strong the wave is, and a mean would keep only slow changes of its level"}
    if kind == "count":
        height = float(np.percentile(nonzero, 99)) if len(nonzero) else float(q[5])
        return {
            "families": ["statistical", "structural"],
            "detectors": [{"type": "SpikeDetector", "min_height": round(height, 3), "top_k": 4}],
            "resample": "sum",
        }
    spread = mad if mad > 0 else float(q[5] - q[1]) / 3 or 1.0
    within = within if within > 0 else spread
    return {
        "families": ["statistical", "structural"],
        "detectors": [
            {"type": "TrendDetector"},
            {"type": "SpikeDetector", "min_prominence": round(3 * within, 3), "top_k": 3},
        ],
        "prominence_across_records": round(3 * spread, 3),
        "resample": "mean",
    }


def _share(x: float) -> str:
    """A percentage that does not round 99.8% up to 100% or 0.2% down to 0%."""
    if 0.99 < x < 1:
        return ">99%"
    if 0 < x < 0.01:
        return "<1%"
    return f"{x:.0%}"


def format_summary(summary: dict[str, Any]) -> str:
    """A readable text version of ``summarize``'s output."""
    lines = [
        f"{summary['name']} ({summary['dataset_id']}@{summary['dataset_version']}): "
        f"{summary['n_records']} records, {summary['sampled_records']} sampled; "
        f"license {summary['license']}, access {summary['access']}",
        f"Signals start at the same time in every sampled record: {summary['signals_start_together']}",
        f"Suggested grid: {summary.get('suggested_grid') or '-'} (the finest readable grid no finer than the "
        "slowest signal, at most 1440 samples per median record)",
        "",
    ]
    for name, s in summary["signals"].items():
        pct = s.get("percentiles")
        values = (f"p1 {pct['p1']}, median {pct['p50']}, p99 {pct['p99']}, zeros {_share(s['zero_fraction'])}"
                  if pct else s.get("note", ""))
        lines.append(
            f"- {name} [{s.get('kind')}] {s['dtype']}, unit {s['unit'] or '-'}, every {s['period']}, "
            f"~{s['median_length']} samples, in {s['present_in']:.0%} of records, "
            f"missing {s['missing_fraction']:.0%}; {values}"
        )
        warnings = []
        if s.get("kind") == "waveform":
            warnings.append(f"waveform ({s['within_second_share']:.0%} of its variation is within a second): "
                            f"{s['suggestion']['note']}")
        if s.get("scaled_per_record"):
            warnings.append("rescaled to 0-1 in every record: no unit, values and absolute thresholds "
                            "are not comparable between records")
        elif s.get("scaled_0_1") and s.get("kind") != "event":
            warnings.append("no unit and all values within 0-1: probably rescaled, so values have no physical "
                            "meaning and thresholds may differ between records or subjects")
        for warning in warnings:
            lines.append(f"    warning: {warning}")
        if s.get("suggestion", {}).get("families"):
            lines.append(f"    suggested: {s['suggestion']}")
    return "\n".join(lines)
