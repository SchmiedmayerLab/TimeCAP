#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Lock the storage contract between the exporter and its readers.

``test_export_snapshots`` pins *what* the pipeline produces. This module pins
*how* it is stored and read back: the lean Arrow shard layout, a lossless
round trip through ``write_caption_result``, and the training samples that
``time_series_datasets`` builds from the shards. A storage-format change has
to keep the round-trip and training-sample tests green; the layout tests are
expected to change with it and say so explicitly.
"""
from __future__ import annotations

import json

import numpy as np
import pyarrow.feather as feather
import pytest

from conftest import SNAPSHOT_DIR, VARIANTS
from snapshot_utils import assert_matches_snapshot, diff, read_lean_export, values_fingerprint


def _arrow_layout(out_dir):
    shards = sorted(out_dir.rglob("recordings_*.arrow"))
    table = feather.read_table(shards[0])
    metadata = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
    return {
        "shard_files": [shard.name for shard in shards],
        "schema": [f"{field.name}: {field.type}" for field in table.schema],
        "metadata": metadata,
    }


@pytest.mark.parametrize("variant", VARIANTS)
def test_lean_arrow_layout(exports, variant):
    assert_matches_snapshot(SNAPSHOT_DIR / f"lean_layout_{variant}.json", _arrow_layout(exports[variant].out_dir))


@pytest.mark.parametrize("variant", VARIANTS)
def test_write_read_round_trip_is_lossless(exports, variant, tmp_path):
    """Rows read back from disk rebuild into Recordings that export identically."""
    from exporters.lean import _recording_to_dict, write_caption_result
    from timef.schema import Annotation, CaptionResult, Recording

    rows = read_lean_export(exports[variant].out_dir)
    recordings = []
    for row in rows:
        recordings.append(
            Recording(
                row_id=row["row_id"],
                user_id=row["user_id"],
                date=row["date"],
                values=np.asarray(row["values"], dtype=np.float32),
                channel_names=tuple(row["channel_names"]),
                display_names=tuple(row["display_names"]),
                units=tuple(row["units"]),
                has_any_data=np.asarray(row["has_any_data"], dtype=bool),
                channel_variance=np.asarray(row["channel_variance"], dtype=np.float32),
                total_nonwear_minutes=row["total_nonwear_minutes"],
                wear_pct=row["wear_pct"],
                annotations=[
                    Annotation(
                        caption_type=a["caption_type"],
                        text=a["text"],
                        channel_idxs=tuple(a["channel_idxs"]),
                        window=None if a["window_start"] is None else (a["window_start"], a["window_end"]),
                        label=a["label"],
                    )
                    for a in row["annotations"]
                ],
            )
        )
    write_caption_result(CaptionResult(rows=recordings), tmp_path / "again")
    again = read_lean_export(tmp_path / "again")
    assert diff(json.loads(json.dumps(rows)), json.loads(json.dumps(again))) == []
    assert [_recording_to_dict(r)["annotations"] for r in recordings] == [r["annotations"] for r in again]


def test_shards_split_at_rows_per_shard(exports, tmp_path):
    from exporters.lean import write_caption_result
    from timef.schema import CaptionResult

    rows = read_lean_export(exports["weekly"].out_dir)
    assert len(rows) == 3
    recordings = _rebuild_minimal(rows)
    write_caption_result(CaptionResult(rows=recordings), tmp_path, rows_per_shard=2)
    names = sorted(p.name for p in tmp_path.glob("recordings_*.arrow"))
    assert names == ["recordings_0000.arrow", "recordings_0001.arrow"]
    assert [r["row_id"] for r in read_lean_export(tmp_path)] == [r["row_id"] for r in rows]


def test_empty_result_writes_nothing(tmp_path):
    from exporters.lean import write_caption_result
    from timef.schema import CaptionResult

    write_caption_result(CaptionResult(), tmp_path / "empty")
    assert list((tmp_path / "empty").iterdir()) == []


def _rebuild_minimal(rows):
    from timef.schema import Recording

    return [
        Recording(
            row_id=row["row_id"],
            user_id=row["user_id"],
            date=row["date"],
            values=np.asarray(row["values"], dtype=np.float32),
            channel_names=tuple(row["channel_names"]),
            display_names=tuple(row["display_names"]),
            units=tuple(row["units"]),
            has_any_data=np.asarray(row["has_any_data"], dtype=bool),
            channel_variance=np.asarray(row["channel_variance"], dtype=np.float32),
        )
        for row in rows
    ]


# ---------------------------------------------------------------------------
# What the training and evaluation code sees
# ---------------------------------------------------------------------------

def _fresh_caption_dataset_class():
    # QADataset caches formatted splits on the class; a new subclass per test
    # keeps tests independent of each other.
    from time_series_datasets.mhc_caption_qa_dataset import MHCCaptionQADataset

    return type("SnapshotCaptionQADataset", (MHCCaptionQADataset,), {})


def _split_file(tmp_path, rows):
    users = sorted({row["user_id"] for row in rows})
    splits = {"train": users[:1], "validation": users[1:2], "test": users[2:]}
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(splits))
    return path


def _sample_summary(sample: dict) -> dict:
    return {
        "pre_prompt": sample["pre_prompt"],
        "post_prompt": sample["post_prompt"],
        "answer": sample["answer"],
        "time_series_text": list(sample["time_series_text"]),
        "time_series": values_fingerprint(np.stack([np.asarray(ts) for ts in sample["time_series"]])),
    }


@pytest.mark.parametrize("variant", ["weekly", "daily"])
def test_caption_training_samples_match_snapshot(exports, variant, tmp_path):
    rows = read_lean_export(exports[variant].out_dir)
    dataset_cls = _fresh_caption_dataset_class()
    split_file = _split_file(tmp_path, rows)
    summary = {}
    for split in ("train", "validation", "test"):
        dataset = dataset_cls(split, "<eos>", export_dir=exports[variant].out_dir, split_file=split_file)
        summary[split] = [_sample_summary(dataset[i]) for i in range(len(dataset))]
    assert sum(len(v) for v in summary.values()) == len({r["user_id"] for r in rows})
    assert_matches_snapshot(SNAPSHOT_DIR / f"training_samples_{variant}.json", summary)


def test_eval_context_rebuilds_recording(exports, tmp_path):
    rows = read_lean_export(exports["weekly"].out_dir)
    dataset_cls = _fresh_caption_dataset_class()
    dataset = dataset_cls("train", "<eos>", export_dir=exports["weekly"].out_dir, split_file=_split_file(tmp_path, rows))
    recording, answer = dataset.get_eval_context(0)
    source = rows[0]
    assert recording.user_id == source["user_id"]
    assert recording.channel_names == tuple(source["channel_names"])
    assert values_fingerprint(recording.values) == values_fingerprint(source["values"])
    assert answer == " ".join(a["text"] for a in source["annotations"] if a["text"])
