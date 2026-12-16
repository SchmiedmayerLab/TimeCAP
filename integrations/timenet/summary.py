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
- ``count``: non-negative whole numbers, mostly zero (steps, flights).
  Statistical captions and spikes above a height; ``sum`` when resampled.
- ``continuous``: anything else (heart rate, temperature). Statistical,
  trend and spike captions; ``mean`` when resampled.
- ``constant``: a single value; nothing to caption.

The suggestions are only starting points: the thresholds come from the
sampled values (for example a spike prominence of three robust standard
deviations), and the person who knows the data decides.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from integrations.timenet.source import PERIOD_US, signal_values

_MAX_VALUES = 500_000  # values kept per signal for percentiles


def describe_period(period_us: int) -> str:
    """``60000000`` -> ``"1 minute"``; falls back to microseconds."""
    for unit, size in sorted(PERIOD_US.items(), key=lambda item: -item[1]):
        if period_us % size == 0:
            n = period_us // size
            return f"{n} {unit[:-1]}" + ("s" if n != 1 else "")
    return f"{period_us} us"


def summarize(reader, *, max_records: int = 50, seed: int = 0) -> dict[str, Any]:
    """A JSON-ready summary of ``reader`` (an open ``TimeFReader``) from up to ``max_records`` records."""
    from timenet.reader import LoadPlan

    ids = list(reader.record_ids())
    rng = np.random.default_rng(seed)
    sample = sorted(rng.choice(len(ids), size=min(max_records, len(ids)), replace=False)) if ids else []
    sample_ids = [ids[i] for i in sample]

    info: dict[str, dict[str, Any]] = defaultdict(lambda: {"periods": set(), "lengths": [], "present": 0,
                                                           "values": [], "n": 0, "missing": 0})
    starts_per_record = []
    for record in reader.iter_records(sample_ids, with_annotations=False, load=LoadPlan.ALL_EAGER):
        starts = set()
        for signal in record.signals:
            entry = info[signal.name]
            entry["present"] += 1
            entry.setdefault("dtype", str(signal.spec.dtype))
            entry.setdefault("unit", None if signal.spec.unit_value is None else str(signal.spec.unit_value))
            entry.setdefault("display_name", signal.spec.name or signal.name)
            axis = signal.time_axis
            period = getattr(axis, "period_us", None)
            entry["periods"].add(None if period is None else (int(period) if period.denominator == 1 else float(period)))
            values = signal_values(signal)
            entry["lengths"].append(len(values))
            entry["n"] += len(values)
            entry["missing"] += int(np.isnan(values).sum())
            entry["values"].append(values[~np.isnan(values)])
            starts.add(signal.span_us[0])
        starts_per_record.append(len(starts))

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
        "signals": signals,
    }


def _describe(name: str, entry: dict, values: np.ndarray, periods: list, n_records: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "display_name": entry["display_name"],
        "dtype": entry["dtype"],
        "unit": entry["unit"],
        "periods_us": periods,
        "period": ", ".join(describe_period(int(p)) for p in periods if float(p).is_integer()) or "irregular",
        "present_in": round(entry["present"] / max(n_records, 1), 3),
        "median_length": int(np.median(entry["lengths"])) if entry["lengths"] else 0,
        "missing_fraction": round(entry["missing"] / max(entry["n"], 1), 3),
    }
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
    mad = float(np.median(np.abs(values - q[3]))) * 1.4826
    distinct = np.unique(values[:10_000])
    if entry["dtype"] == "bool" or set(distinct.tolist()) <= {0.0, 1.0} and len(distinct) == 2:
        kind = "event"
    elif len(distinct) == 1:
        kind = "constant"
    elif whole and q[0] >= 0 and out["zero_fraction"] >= 0.3:
        kind = "count"
    else:
        kind = "continuous"
    out["kind"] = kind
    out["suggestion"] = _suggest(kind, q, mad, nonzero)
    return out


def _suggest(kind: str, q: np.ndarray, mad: float, nonzero: np.ndarray) -> dict[str, Any]:
    if kind == "event":
        return {"families": ["semantic"], "group": "activity", "resample": "max"}
    if kind == "constant":
        return {"families": []}
    if kind == "count":
        height = float(np.percentile(nonzero, 99)) if len(nonzero) else float(q[5])
        return {
            "families": ["statistical", "structural"],
            "detectors": [{"type": "SpikeDetector", "min_height": round(height, 3), "top_k": 4}],
            "resample": "sum",
        }
    spread = mad if mad > 0 else float(q[5] - q[1]) / 3 or 1.0
    return {
        "families": ["statistical", "structural"],
        "detectors": [
            {"type": "TrendDetector"},
            {"type": "SpikeDetector", "min_prominence": round(3 * spread, 3), "top_k": 3},
        ],
        "resample": "mean",
    }


def format_summary(summary: dict[str, Any]) -> str:
    """A readable text version of ``summarize``'s output."""
    lines = [
        f"{summary['name']} ({summary['dataset_id']}@{summary['dataset_version']}): "
        f"{summary['n_records']} records, {summary['sampled_records']} sampled; "
        f"license {summary['license']}, access {summary['access']}",
        f"Signals start at the same time in every sampled record: {summary['signals_start_together']}",
        "",
    ]
    for name, s in summary["signals"].items():
        pct = s.get("percentiles")
        values = (f"p1 {pct['p1']}, median {pct['p50']}, p99 {pct['p99']}, zeros {s['zero_fraction']:.0%}"
                  if pct else s.get("note", ""))
        lines.append(
            f"- {name} [{s.get('kind')}] {s['dtype']}, unit {s['unit'] or '-'}, every {s['period']}, "
            f"~{s['median_length']} samples, in {s['present_in']:.0%} of records, "
            f"missing {s['missing_fraction']:.0%}; {values}"
        )
        if s.get("suggestion", {}).get("families"):
            lines.append(f"    suggested: {s['suggestion']}")
    return "\n".join(lines)
