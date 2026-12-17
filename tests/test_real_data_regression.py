#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Optional regression check on the real (restricted) datasets.

Skipped unless you select it explicitly::

    pytest -m real_data

It runs the production export scripts on the real datasets and compares one
hash per exported row with a snapshot stored *outside* the repository, so no
participant-derived data is ever committed. On first use, generate the
snapshot on the reference commit::

    TIMECAP_UPDATE_SNAPSHOTS=1 pytest -m real_data

Environment variables:

- ``TIMECAP_REAL_SNAPSHOT_DIR``: where snapshots live
  (default ``~/TimeCap/results/output-snapshots``).
- ``TIMECAP_REAL_MAX_ROWS``: rows per dataset; ``0`` means all (default 200).
- ``MHC_WEEKLY_DATASET_DIR``, ``MHC_DATASET_DIR``, ``WESAD_TIMEF_DATASET_DIR``:
  dataset locations, with the same defaults as the export scripts.
  A dataset that is not present is skipped.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from snapshot_utils import canonical_row, read_lean_export, row_digest, updating_snapshots, write_snapshot

pytestmark = pytest.mark.real_data

DATASETS = {
    "weekly": ("MHC_WEEKLY_DATASET_DIR", "data/mhc_weekly"),
    "daily": ("MHC_DATASET_DIR", "data/mhc"),
    "wesad": ("WESAD_TIMEF_DATASET_DIR", "data/wesad_timef"),
}


def _snapshot_dir() -> Path:
    default = Path.home() / "TimeCap" / "results" / "output-snapshots"
    return Path(os.environ.get("TIMECAP_REAL_SNAPSHOT_DIR", default)).expanduser()


def _max_rows() -> int:
    return int(os.environ.get("TIMECAP_REAL_MAX_ROWS", "200"))


@pytest.mark.parametrize("variant", sorted(DATASETS))
def test_real_export_matches_snapshot(variant, tmp_path):
    env_key, default = DATASETS[variant]
    dataset_dir = Path(os.environ.get(env_key, REPO_ROOT / default))
    if not dataset_dir.exists():
        pytest.skip(f"{variant} dataset not found at {dataset_dir}")

    max_rows = _max_rows()
    out_dir = tmp_path / variant
    if variant == "wesad":
        cmd = [sys.executable, "scripts/export_wesad_captions.py", "--wesad-dataset-dir", str(dataset_dir)]
    else:
        cmd = [sys.executable, "scripts/export_captions.py", "--variant", variant]
    cmd += ["--out", str(out_dir)]
    if max_rows:
        cmd += ["--max_rows", str(max_rows)]
    env = dict(os.environ, **{env_key: str(dataset_dir)})
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    rows = read_lean_export(out_dir)
    actual = {
        "rows": len(rows),
        "annotations": sum(len(row["annotations"]) for row in rows),
        "digests": {row["row_id"]: row_digest(canonical_row(row)) for row in rows},
    }
    snapshot = _snapshot_dir() / f"real_{variant}_rows{max_rows or 'all'}.json"
    if updating_snapshots():
        write_snapshot(snapshot, actual)
        return
    if not snapshot.exists():
        pytest.skip(f"no snapshot at {snapshot}; create one on the reference commit with TIMECAP_UPDATE_SNAPSHOTS=1")

    expected = json.loads(snapshot.read_text())
    changed = [rid for rid, digest in actual["digests"].items() if expected["digests"].get(rid) != digest]
    missing = sorted(set(expected["digests"]) - set(actual["digests"]))
    counts = (actual["rows"], actual["annotations"])
    expected_counts = (expected["rows"], expected["annotations"])
    assert not changed and not missing and counts == expected_counts, (
        f"{len(changed)} changed and {len(missing)} missing rows, e.g. {(changed + missing)[:5]}; "
        f"rows and annotations {counts}, expected {expected_counts}"
    )
