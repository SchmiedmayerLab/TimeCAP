#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Run TimeCap on TimeNet datasets and check the captions-only child datasets.

The synthetic test datasets are written as TimeNet parents, captioned with
``scripts/caption_timenet.py``, and the captions read back from the child must
equal the lean export snapshots. Skipped without the optional timenet package,
except the check of the install hint.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT, SNAPSHOT_DIR, VARIANTS
from snapshot_utils import diff, load_snapshot


def _has_timenet() -> bool:
    try:
        import timenet  # noqa: F401
    except ImportError:
        return False
    return True


needs_timenet = pytest.mark.skipif(not _has_timenet(), reason="optional timenet package not installed")

PROFILE = {"daily": "mhc-daily", "weekly": "mhc-weekly", "wesad": "wesad"}


@dataclass
class Child:
    parent_dir: Path
    child_dir: Path
    registry: Path
    stdout: str


def run_caption_timenet(parent_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/caption_timenet.py", str(parent_dir), *args],
                          cwd=REPO_ROOT, capture_output=True, text=True)


def _child(parent_dir: Path, registry: Path, profile: str, dataset_id: str) -> Child:
    proc = run_caption_timenet(parent_dir, "--profile", profile, "--dataset_id", dataset_id)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return Child(parent_dir, registry / dataset_id / "0.1.0", registry, proc.stdout)


@pytest.fixture(scope="session")
def timenet_registry(synthetic_datasets, tmp_path_factory) -> Path:
    from timenet_parents import build_parent

    registry = tmp_path_factory.mktemp("timenet_registry")
    for variant in VARIANTS:
        build_parent(variant, synthetic_datasets[variant], registry)
    return registry


@pytest.fixture(scope="session")
def children(timenet_registry) -> dict[str, Child]:
    return {
        variant: _child(timenet_registry / f"timecap-test/{variant}/1.0.0", timenet_registry,
                        PROFILE[variant], f"timecap-test/{variant}-captions")
        for variant in VARIANTS
    }


def _caption_dict(caption) -> dict:
    start, end = caption.window if caption.window is not None else (None, None)
    return {"caption_type": caption.caption_type, "channel_idxs": list(caption.channel_idxs),
            "label": caption.label, "text": caption.text, "window_end": end, "window_start": start}


@needs_timenet
@pytest.mark.parametrize("variant", VARIANTS)
def test_captions_match_lean_snapshot(children, variant):
    from integrations.timenet.child import read_captions

    child = children[variant]
    captions = read_captions(child.child_dir, sources_root=child.registry)
    expected = {row["row_id"]: row["annotations"] for row in load_snapshot(SNAPSHOT_DIR / f"export_{variant}.json")}
    actual = {row_id: [_caption_dict(c) for c in rows] for row_id, rows in captions.items()}
    assert diff(expected, actual) == []


@needs_timenet
@pytest.mark.parametrize("variant", VARIANTS)
def test_child_stores_no_signal_values(children, variant):
    child = children[variant]
    files = sorted(str(p.relative_to(child.child_dir)) for p in child.child_dir.rglob("*") if p.is_file())
    assert files == ["control.duckdb", "manifest.json"]
    manifest = json.loads((child.child_dir / "manifest.json").read_text())
    assert list(manifest["payload_sources"]) == [f"timecap-test/{variant}@1.0.0"]


@needs_timenet
def test_child_reads_signals_from_parent_and_keeps_its_terms(children):
    from timenet.reader import LoadPlan, TimeFReader

    from integrations.timenet.source import signal_values
    from timenet_parents import ACCESS_URL

    child = children["weekly"]

    def values(path):
        with TimeFReader.open(path, sources_root=child.registry) as reader:
            return [np.stack([signal_values(s) for s in record.signals])
                    for record in reader.iter_records(load=LoadPlan.ALL_EAGER)]

    for parent_values, child_values in zip(values(child.parent_dir), values(child.child_dir), strict=True):
        np.testing.assert_array_equal(parent_values, child_values)
    with TimeFReader.open(child.child_dir, sources_root=child.registry) as reader:
        assert reader.metadata.access == "restricted"
        assert reader.metadata.access_url == ACCESS_URL
        assert str(reader.metadata.parents["source"].dataset_id) == "timecap-test/weekly"


@needs_timenet
def test_generic_profile_captions_any_dataset(timenet_registry):
    from integrations.timenet.child import read_captions

    child = _child(timenet_registry / "timecap-test/wesad/1.0.0", timenet_registry, "generic",
                   "timecap-test/wesad-generic")
    captions = read_captions(child.child_dir, sources_root=timenet_registry)
    types = {c.caption_type for rows in captions.values() for c in rows}
    assert captions and types <= {"statistical", "structural"} and "statistical" in types


@needs_timenet
def test_windows_split_records(timenet_registry):
    from integrations.timenet.child import read_captions

    # Daily records are 1440 minutes; 720-sample windows give two windows per record.
    child = _child(timenet_registry / "timecap-test/daily/1.0.0", timenet_registry, "generic",
                   "timecap-test/daily-halves")
    proc = run_caption_timenet(child.parent_dir, "--profile", "generic", "--window_samples", "720",
                               "--dataset_id", "timecap-test/daily-halves", "--dataset_version", "0.2.0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    whole = read_captions(child.child_dir, sources_root=timenet_registry)
    halves = read_captions(timenet_registry / "timecap-test/daily-halves/0.2.0", sources_root=timenet_registry)
    assert sorted(halves) == sorted(f"{row_id}:{start}" for row_id in whole for start in (0, 720))


@needs_timenet
def test_caption_without_channels_is_stored_on_the_record(timenet_registry, tmp_path):
    from timenet.reader import TimeFReader

    from integrations.timenet.child import child_metadata, read_captions, write_child
    from integrations.timenet.profiles import PROFILES
    from integrations.timenet.source import iter_windows
    from timef.schema import Annotation

    # A caption whose channels have no signal in the record goes on the record itself: with the
    # wesad-native profile every caption does, since its 1 Hz channels are derived. The synthetic
    # parents never hit this, so add a caption without channels: it must read back unchanged.
    parent_dir = timenet_registry / "timecap-test/daily/1.0.0"
    registry = tmp_path / "registry"
    import shutil
    shutil.copytree(timenet_registry, registry)
    with TimeFReader.open(registry / "timecap-test/daily/1.0.0", sources_root=registry) as parent:
        config = PROFILES["generic"].config(parent)
        windows = list(iter_windows(parent, config, dataset_id="timecap-test/daily", max_records=2))
        for window in windows:
            window.recording.annotations.append(Annotation("summary", "A day without channels.", (), (0, 9)))
        metadata = child_metadata(parent.metadata, dataset_id="timecap-test/no-channels", dataset_version="0.1.0")
        child_dir = write_child(parent, windows, metadata=metadata, path=registry)
    captions = read_captions(child_dir, sources_root=registry)
    assert parent_dir.exists() and captions
    assert {w.recording.row_id: w.recording.annotations for w in windows} == captions


def test_missing_timenet_gives_install_hint(tmp_path):
    code = ("import runpy, sys; sys.modules['timenet'] = None; "
            f"sys.argv = ['caption_timenet.py', {str(tmp_path)!r}]; "
            "runpy.run_path('scripts/caption_timenet.py', run_name='__main__')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "pip install -r integrations/timenet/requirements.txt" in proc.stderr


def test_window_date_moves_with_the_window():
    from integrations.timenet.source import window_date

    day_us = 24 * 3600 * 1_000_000
    assert window_date("2026-01-01", 0) == "2026-01-01"
    assert window_date("2026-01-01", day_us) == "2026-01-02"
    assert window_date("2026-01-31", 2 * day_us - 1) == "2026-02-01"  # whole days only
    assert window_date("2026-01-01T23:00:00+00:00", 3600 * 1_000_000) == "2026-01-02T00:00:00+00:00"
    assert window_date("week 3", day_us) == "week 3"
    assert window_date(None, day_us) == ""
