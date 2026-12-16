#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Caption a TimeNet dataset and write the captions as a child dataset.

The child stores only TimeCap's captions; its signals stay in the parent.
Needs the optional timenet package: pip install -r integrations/timenet/requirements.txt

Usage:
    python scripts/caption_timenet.py <registry>/<org>/<name>/<version> --profile generic
    python scripts/caption_timenet.py <version_dir> --profile mhc-daily --dataset_id myorg/mhc-captions
    python scripts/caption_timenet.py <version_dir> --profile integrations/timenet/examples/heart_rate_steps.py:PROFILE
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

# allow running from repo root or scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integrations.timenet.captions import require_timenet  # noqa: E402
from integrations.timenet.profiles import PROFILES  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Caption a TimeNet dataset into a captions-only child dataset.")
    parser.add_argument("parent", help="Version directory of the TimeNet dataset to caption.")
    parser.add_argument("--profile", default="generic",
                        help="Channels and extractors to use: a built-in profile, or <file.py|module>:<NAME> "
                             "for your own. " +
                             " ".join(f"{name}: {p.description}" for name, p in sorted(PROFILES.items())))
    parser.add_argument("--registry", default=None,
                        help="Registry root that holds the parent and receives the child "
                             "(default: three levels above the parent directory).")
    parser.add_argument("--dataset_id", default=None,
                        help="ID of the child dataset (default: <parent id>-timecap).")
    parser.add_argument("--dataset_version", default="0.1.0", help="Version of the child dataset.")
    parser.add_argument("--window_samples", type=int, default=None,
                        help="Window length in samples (default: the profile's). Single-level profiles only.")
    parser.add_argument("--max_records", type=int, default=None, help="Cap on records (for smoke tests).")
    args = parser.parse_args()
    require_timenet()

    from timenet.reader import TimeFReader

    from integrations.timenet.child import child_metadata, write_child
    from integrations.timenet.profiles import caption_windows, load_profile

    parent_dir = Path(args.parent).resolve()
    registry = Path(args.registry).resolve() if args.registry else parent_dir.parents[2]
    profile = load_profile(args.profile)

    with TimeFReader.open(parent_dir, sources_root=registry) as parent:
        meta = parent.metadata
        skipped: Counter = Counter()
        windows = list(caption_windows(parent, profile, dataset_id=meta.dataset_id,
                                       window_samples=args.window_samples, max_records=args.max_records,
                                       skipped=skipped))
        per_level = Counter(w.level for w in windows)
        for level, count in per_level.items():
            n_captions = sum(len(w.recording.annotations) for w in windows if w.level == level)
            name = f"level {level}: " if level is not None else ""
            print(f"Captioned {name}{count} windows, {n_captions} annotations")
        print(f"Skipped: {({k: v for k, v in skipped.items() if v}) or 'nothing'}")

        metadata = child_metadata(meta, dataset_id=args.dataset_id or f"{meta.dataset_id}-timecap",
                                  dataset_version=args.dataset_version)
        child_dir = write_child(parent, windows, metadata=metadata, path=registry)
    print(f"Wrote captions-only child dataset to {child_dir}" if child_dir else "Nothing to write")


if __name__ == "__main__":
    main()
