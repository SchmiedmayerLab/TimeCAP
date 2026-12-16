#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Check that TimeCap captions a TimeNet dataset exactly as it captions the original source.

Runs both paths over the same data and compares them window by window:

- original: TimeCap's own loader and transformer on the source files
  (``MHCDataset`` + ``MHCTransformer`` on OpenMHC's ``processed/daily_hf``,
  ``WESADDataset`` + ``WESADTransformer`` on the raw WESAD folders);
- TimeNet: the upstream TimeNet dataset read through ``integrations/timenet``
  with the ``openmhc`` or ``wesad-native`` profile.

Both feed the same annotator. The script compares the value matrices (NaN-aware) and the
captions (type, text, channels, window, label), and writes aggregate counts as JSON. The output
names no participant and shows no value, so it can be shared for data under a use agreement.

Usage:
    python scripts/check_timenet_parity.py openmhc <version_dir> <registry> <daily_hf dir> --out parity.json
    python scripts/check_timenet_parity.py wesad <version_dir> <registry> <WESAD dir> --out parity.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integrations.timenet.profiles import PROFILES  # noqa: E402
from integrations.timenet.source import iter_windows  # noqa: E402


def caption_tuples(recording) -> list[tuple]:
    return [(a.caption_type, a.text, tuple(a.channel_idxs), a.window, repr(a.label)) for a in recording.annotations]


def compare(original, timenet, stats: Counter, channel_diffs: Counter, type_diffs: Counter) -> bool:
    """Compare two captioned recordings of one window; count what differs."""
    a, b = original.values, timenet.values
    same_values = a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if not same_values and a.shape == b.shape:
        for idx, name in enumerate(original.channel_names):
            if not np.array_equal(a[idx], b[idx], equal_nan=True):
                channel_diffs[name] += 1
    ca, cb = caption_tuples(original), caption_tuples(timenet)
    same_captions = ca == cb
    if not same_captions:
        for caption_type in {c[0] for c in ca} | {c[0] for c in cb}:
            if [c for c in ca if c[0] == caption_type] != [c for c in cb if c[0] == caption_type]:
                type_diffs[caption_type] += 1
    stats["windows"] += 1
    stats["captions_original"] += len(ca)
    stats["captions_timenet"] += len(cb)
    stats["identical_values"] += same_values
    stats["identical_captions"] += same_captions
    return same_values and same_captions


def _sharded(windows, args):
    """Keep every n-th record, from the i-th, for ``--shard i/n``; the shards cover every record once."""
    if args.shard is None:
        return windows
    i, n = (int(part) for part in args.shard.split("/"))
    position = iter(range(10**9))

    def shard_windows(record, config, *, dataset_id):
        return windows(record, config, dataset_id=dataset_id) if next(position) % n == i else iter(())
    return shard_windows


def run_openmhc(args, annotator, config, reader) -> tuple[Counter, Counter, Counter]:
    from mhc.dataset import MHCDataset
    from mhc.transformer import MHCTransformer

    dataset = MHCDataset(dataset_dir=args.source)
    keys = [(u, d[:10]) for u, d in zip(dataset.ds["user_id"], dataset.ds["date"])]
    index = {key: i for i, key in enumerate(keys)}
    transformer = MHCTransformer(config)
    stats, channel_diffs, type_diffs = Counter(), Counter(), Counter()
    seen = set()
    for window in iter_windows(reader, config, dataset_id=reader.metadata.dataset_id, window_samples=1440,
                               max_records=args.max_records, windows=_sharded(PROFILES["openmhc"].windows, args)):
        new = window.recording
        new.annotations.extend(annotator.annotate(new))
        key = (new.user_id, new.date[:10])
        if key not in index:
            stats["timenet_windows_not_in_source"] += 1
            continue
        seen.add(key)
        old = transformer.transform_row(dataset[index[key]])
        old.annotations.extend(annotator.annotate(old))
        compare(old, new, stats, channel_diffs, type_diffs)
        if old.row_id != new.row_id:
            stats["row_id_differs"] += 1  # captions pick templates by row id
    if args.max_records is None and args.shard is None:
        stats["source_days_not_captioned"] = len(index) - len(seen)
    return stats, channel_diffs, type_diffs


def run_wesad(args, annotator, config, reader) -> tuple[Counter, Counter, Counter]:
    from wesad.dataset import WESADDataset
    from wesad.transformer import WESADTransformer

    dataset = WESADDataset(dataset_dir=args.source)
    by_subject = {Path(dataset[i]["subject_dir"]).name: i for i in range(len(dataset))}
    transformer = WESADTransformer(config)
    stats, channel_diffs, type_diffs = Counter(), Counter(), Counter()
    for window in iter_windows(reader, config, dataset_id=reader.metadata.dataset_id,
                               max_records=args.max_records, windows=PROFILES["wesad-native"].windows):
        new = window.recording
        new.annotations.extend(annotator.annotate(new))
        old = transformer.transform_row(dataset[by_subject[new.user_id]])
        old.annotations.extend(annotator.annotate(old))
        same = compare(old, new, stats, channel_diffs, type_diffs)
        if old.row_id != new.row_id:
            stats["row_id_differs"] += 1
        if not same:
            # WESAD is open data: naming the subject helps a reader find the cause.
            stats[f"differs:{new.user_id}"] += 1
    return stats, channel_diffs, type_diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=["openmhc", "wesad"])
    parser.add_argument("version_dir", help="Version directory of the upstream TimeNet dataset.")
    parser.add_argument("registry", help="Registry root that holds it.")
    parser.add_argument("source", help="The original source: OpenMHC's processed/daily_hf, or the WESAD folder.")
    parser.add_argument("--max_records", type=int, default=None, help="Cap on TimeNet records (for smoke tests).")
    parser.add_argument("--shard", default=None, help="i/n: compare only every n-th record, from the i-th.")
    parser.add_argument("--out", default=None, help="Write the counts as JSON here.")
    args = parser.parse_args()

    from timenet.reader import TimeFReader

    profile = PROFILES["openmhc" if args.dataset == "openmhc" else "wesad-native"]
    started = time.time()
    with TimeFReader.open(Path(args.version_dir), sources_root=Path(args.registry)) as reader:
        config = profile.config(reader)
        annotator = profile.annotator(config)
        run = run_openmhc if args.dataset == "openmhc" else run_wesad
        stats, channel_diffs, type_diffs = run(args, annotator, config, reader)
    result = {
        "dataset": args.dataset,
        "shard": args.shard,
        "seconds": round(time.time() - started),
        "counts": dict(stats),
        "windows_with_channel_value_differences": dict(channel_diffs.most_common()),
        "windows_with_caption_type_differences": dict(type_diffs.most_common()),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
