#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = TESTS_DIR / "snapshots"

for path in (REPO_ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import synthetic_data  # noqa: E402


@dataclass
class ExportRun:
    variant: str
    dataset_dir: Path
    out_dir: Path
    stdout: str


def run_export(variant: str, dataset_dir: Path, out_dir: Path) -> ExportRun:
    """Run the production export script for ``variant`` as a subprocess.

    Running the scripts themselves (instead of re-creating their extractor
    setup here) means the snapshots follow exactly what ``scripts/`` does.
    """
    env = dict(os.environ)
    env.pop("TIMECAP_UPDATE_SNAPSHOTS", None)
    if variant == "wesad":
        cmd = [
            sys.executable, "scripts/export_wesad_captions.py",
            "--wesad-dataset-dir", str(dataset_dir), "--out", str(out_dir),
        ]
    else:
        env_key = "MHC_WEEKLY_DATASET_DIR" if variant == "weekly" else "MHC_DATASET_DIR"
        env[env_key] = str(dataset_dir)
        cmd = [sys.executable, "scripts/export_captions.py", "--variant", variant, "--out", str(out_dir)]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"export for {variant} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return ExportRun(variant, dataset_dir, out_dir, proc.stdout)


SAVERS = {
    "weekly": synthetic_data.save_weekly,
    "daily": synthetic_data.save_daily,
    "wesad": synthetic_data.save_wesad,
}
VARIANTS = tuple(SAVERS)


@pytest.fixture(scope="session")
def synthetic_datasets(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("synthetic_datasets")
    return {variant: saver(root / variant) for variant, saver in SAVERS.items()}


@pytest.fixture(scope="session")
def exports(synthetic_datasets, tmp_path_factory) -> dict[str, ExportRun]:
    root = tmp_path_factory.mktemp("exports")
    return {
        variant: run_export(variant, dataset_dir, root / variant)
        for variant, dataset_dir in synthetic_datasets.items()
    }
