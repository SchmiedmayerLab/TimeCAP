#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Check the write side of the TimeNet integration on a real dataset.

Captions a TimeNet dataset with a profile, writes the captions as a captions-only child dataset
(as ``scripts/caption_timenet.py`` does), reads the child back, and compares every caption with
the one TimeCap produced: type, text, channels, window and label. It also checks that the child
stores no signal values and reads its signals from the parent. Prints aggregate counts only.

Usage:
    python scripts/check_timenet_roundtrip.py <version_dir> <registry> --profile wesad-native
    python scripts/check_timenet_roundtrip.py <version_dir> <registry> --profile openmhc --max_records 300
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integrations.timenet.profiles import PROFILES  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version_dir")
    parser.add_argument("registry", help="Registry root holding the parent; the child is written here.")
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--max_records", type=int, default=None)
    args = parser.parse_args()

    from timenet.reader import LoadPlan, TimeFReader

    from integrations.timenet.child import child_metadata, read_captions, write_child
    from integrations.timenet.source import iter_windows

    profile = PROFILES[args.profile]
    registry = Path(args.registry)
    with TimeFReader.open(Path(args.version_dir), sources_root=registry) as parent:
        config = profile.config(parent)
        annotator = profile.annotator(config)
        windows = []
        for window in iter_windows(parent, config, dataset_id=parent.metadata.dataset_id,
                                   window_samples=profile.window_samples, max_records=args.max_records,
                                   windows=profile.windows):
            window.recording.annotations.extend(annotator.annotate(window.recording))
            windows.append(window)
        dataset_id = f"{parent.metadata.dataset_id}-roundtrip"
        metadata = child_metadata(parent.metadata, dataset_id=dataset_id, dataset_version="0.1.0")
        child_dir = write_child(parent, windows, metadata=metadata, path=registry)
        parent_records = {window.record_id for window in windows}

    stored = read_captions(child_dir, sources_root=registry)
    counts = Counter(windows=len(windows), captions=sum(len(w.recording.annotations) for w in windows))
    no_channel = Counter()
    for window in windows:
        produced = window.recording.annotations
        back = stored.get(window.recording.row_id, [])
        no_channel["captions_without_channels"] += sum(1 for c in produced if not c.channel_idxs)
        if back == produced:
            counts["windows_identical"] += 1
        else:
            counts["windows_differing"] += 1
            counts["captions_lost_or_changed"] += sum(1 for c in produced if c not in back)
    counts["rows_in_child_not_produced"] = len(set(stored) - {w.recording.row_id for w in windows})

    # The child keeps no values of its own: its records are the parent's, read through the import.
    value_files = [p for p in child_dir.rglob("*") if p.is_file() and "time_series" in p.parts]
    with TimeFReader.open(child_dir, sources_root=registry) as child:
        records = list(child.iter_records(with_annotations=False, load=LoadPlan.ALL_EAGER))
        counts["child_records"] = len(records)
        counts["child_records_reading_parent_signals"] = sum(
            1 for record in records if any(s.n_values for s in record.signals))
    counts["child_value_files"] = len(value_files)
    result = {
        "profile": args.profile,
        "parent_records": len(parent_records),
        "counts": dict(counts | no_channel),
        "pass": counts["windows_differing"] == 0 and counts["windows_identical"] == len(windows)
        and counts["rows_in_child_not_produced"] == 0 and counts["child_value_files"] == 0
        and counts["child_records"] == len(parent_records) == counts["child_records_reading_parent_signals"],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
