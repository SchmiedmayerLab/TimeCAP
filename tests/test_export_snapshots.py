#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Lock the caption pipeline's output on synthetic data.

These tests run the production export scripts end to end (dataset loading,
transformer, every extractor and synthesizer, export) and compare the result
with snapshots generated on the reference commit. Any change to caption text,
order, windows, labels, channel metadata or signal values fails here.
"""
from __future__ import annotations

import re

import pytest

from conftest import SNAPSHOT_DIR, VARIANTS, run_export
from snapshot_utils import assert_matches_snapshot, canonical_rows, diff, read_lean_export


@pytest.mark.parametrize("variant", VARIANTS)
def test_export_matches_snapshot(exports, variant):
    rows = read_lean_export(exports[variant].out_dir)
    assert_matches_snapshot(SNAPSHOT_DIR / f"export_{variant}.json", canonical_rows(rows))


@pytest.mark.parametrize("variant", VARIANTS)
def test_export_has_no_failed_rows(exports, variant):
    # export_captions.py swallows per-row exceptions; a silently failing row
    # would shrink the output without failing the snapshot loudly enough.
    match = re.search(r"Captioned (\d+) rows, (\d+) annotations, (\d+) failed", exports[variant].stdout)
    assert match, exports[variant].stdout
    assert int(match.group(3)) == 0


def test_export_is_deterministic(synthetic_datasets, exports, tmp_path):
    again = run_export("weekly", synthetic_datasets["weekly"], tmp_path / "weekly_again")
    first = canonical_rows(read_lean_export(exports["weekly"].out_dir))
    second = canonical_rows(read_lean_export(again.out_dir))
    assert diff(first, second) == []


def _annotations(exports, variant):
    return [a for row in read_lean_export(exports[variant].out_dir) for a in row["annotations"]]


@pytest.mark.parametrize(
    ("variant", "caption_types"),
    [
        ("weekly", {"structural", "semantic", "cross_channel"}),
        ("daily", {"structural", "semantic", "cross_channel"}),
        ("wesad", {"statistical", "structural", "semantic", "cross_channel"}),
    ],
)
def test_synthetic_data_covers_every_caption_type(exports, variant, caption_types):
    seen = {a["caption_type"] for a in _annotations(exports, variant)}
    assert seen == caption_types


def test_synthetic_data_covers_every_cross_channel_label(exports):
    weekly = {a["label"] for a in _annotations(exports, "weekly") if a["caption_type"] == "cross_channel"}
    assert weekly == {
        "sleep_asleep", "sleep_inbed", "in_bed_not_sleeping", "walking", "mind_body_yoga",
        "other_activity", "stationary_hiit", "stationary_strength", "cardio_running", "cardio_cycling",
    }
    wesad = {a["label"] for a in _annotations(exports, "wesad") if a["caption_type"] == "cross_channel"}
    assert wesad == {"stress_response", "calm_baseline", "calm_meditation", "amusement_activation"}


def test_synthetic_data_covers_every_window_shape(exports):
    """Trends, multi-spikes and single-spike points all reach the export.

    Single spikes are stored as a point ``window_start == window_end``; this
    is the edge case a storage change is most likely to break.
    """
    structural = [
        a for variant in VARIANTS for a in _annotations(exports, variant) if a["caption_type"] == "structural"
    ]
    points = [a for a in structural if a["window_start"] == a["window_end"]]
    spans = [a for a in structural if a["window_start"] < a["window_end"]]
    multi = [a for a in spans if "spike" in a["text"]]
    trends = [a for a in spans if "spike" not in a["text"]]
    assert points and multi and trends
    no_window = [a for a in _annotations(exports, "wesad") if a["window_start"] is None]
    assert no_window, "statistical captions have no window"
