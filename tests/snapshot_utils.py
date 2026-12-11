#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Helpers to turn exported recordings into comparable snapshots.

A snapshot describes what the pipeline produced, independent of how it was
stored: one entry per recording with its metadata, a fingerprint of the
signal matrix, and every annotation in order. Storage-specific details (file
names, Arrow schema) are checked separately in ``test_lean_export``.

Set ``TIMECAP_UPDATE_SNAPSHOTS=1`` to rewrite snapshots instead of comparing.
Only do that on the reference commit, never to make a failing test pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow.feather as feather

UPDATE_ENV = "TIMECAP_UPDATE_SNAPSHOTS"
# Relative tolerance for derived floats such as channel variance, whose last
# bits can differ between CPUs because of vectorized summation order.
FLOAT_RTOL = 1e-6


def updating_snapshots() -> bool:
    return os.environ.get(UPDATE_ENV, "") not in ("", "0", "false", "False")


def read_lean_export(export_dir: Path) -> list[dict]:
    """Read rows the same way ``time_series_datasets.mhc_base_qa_dataset`` does."""
    shards = sorted(Path(export_dir).rglob("recordings_*.arrow"))
    rows: list[dict] = []
    for shard in shards:
        rows.extend(feather.read_table(shard).to_pylist())
    return rows


def values_fingerprint(values: Any) -> dict:
    """Exact fingerprint of a (channels, time) matrix, NaN-safe."""
    array = np.asarray(values, dtype=np.float64)
    nan_mask = np.isnan(array)
    filled = np.where(nan_mask, 0.0, array)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(np.ascontiguousarray(filled).tobytes())
    digest.update(np.packbits(nan_mask).tobytes())
    return {
        "shape": list(array.shape),
        "sha256": digest.hexdigest(),
        "nan_per_channel": nan_mask.sum(axis=-1).astype(int).tolist(),
    }


def canonical_row(row: dict) -> dict:
    out = {key: value for key, value in row.items() if key not in ("values", "annotations")}
    out["values"] = values_fingerprint(row["values"])
    out["annotations"] = [dict(annotation) for annotation in row["annotations"]]
    return out


def canonical_rows(rows: Iterable[dict]) -> list[dict]:
    return [canonical_row(row) for row in rows]


def row_digest(row: dict) -> str:
    """Stable hash of one canonical row, for large real-data snapshots."""
    payload = json.dumps(_round_floats(row), sort_keys=True, allow_nan=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _round_floats(value: Any) -> Any:
    # Six significant digits keeps the hash stable across CPUs while still
    # catching any real change in a derived statistic.
    if isinstance(value, float):
        return value if not math.isfinite(value) else float(f"{value:.6g}")
    if isinstance(value, dict):
        return {key: _round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_floats(item) for item in value]
    return value


def diff(expected: Any, actual: Any, path: str = "$") -> list[str]:
    """Return human-readable differences; empty when equal within tolerance."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        problems = []
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                problems.append(f"{path}.{key}: missing (expected {expected[key]!r})")
            elif key not in expected:
                problems.append(f"{path}.{key}: unexpected new field {actual[key]!r}")
            else:
                problems.extend(diff(expected[key], actual[key], f"{path}.{key}"))
        return problems
    if isinstance(expected, list) and isinstance(actual, list):
        problems = []
        if len(expected) != len(actual):
            problems.append(f"{path}: length {len(actual)} != expected {len(expected)}")
        for idx, (exp_item, act_item) in enumerate(zip(expected, actual)):
            problems.extend(diff(exp_item, act_item, f"{path}[{idx}]"))
        return problems
    if isinstance(expected, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if math.isnan(expected) and math.isnan(actual):
            return []
        if math.isclose(expected, actual, rel_tol=FLOAT_RTOL, abs_tol=1e-12):
            return []
        return [f"{path}: {actual!r} != expected {expected!r}"]
    if expected != actual or type(expected) is not type(actual):
        return [f"{path}: {actual!r} != expected {expected!r}"]
    return []


def load_snapshot(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def write_snapshot(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True, allow_nan=True)
        f.write("\n")


def assert_matches_snapshot(path: Path, actual: Any) -> None:
    """Compare ``actual`` against the stored snapshot, or rewrite it."""
    import pytest

    if updating_snapshots():
        write_snapshot(path, actual)
        return
    if not path.exists():
        pytest.fail(
            f"Snapshot {path} does not exist. Generate it on the reference commit "
            f"with {UPDATE_ENV}=1."
        )
    problems = diff(load_snapshot(path), json.loads(json.dumps(actual, allow_nan=True)))
    if problems:
        shown = "\n  ".join(problems[:40])
        more = f"\n  ... and {len(problems) - 40} more" if len(problems) > 40 else ""
        pytest.fail(f"Output differs from {path.name} ({len(problems)} differences):\n  {shown}{more}")
