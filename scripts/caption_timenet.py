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
    parser.add_argument("--profile", choices=sorted(PROFILES), default="generic",
                        help="Channels and extractors to use. " +
                             " ".join(f"{name}: {p.description}" for name, p in sorted(PROFILES.items())))
    parser.add_argument("--registry", default=None,
                        help="Registry root that holds the parent and receives the child "
                             "(default: three levels above the parent directory).")
    parser.add_argument("--dataset_id", default=None,
                        help="ID of the child dataset (default: <parent id>-timecap).")
    parser.add_argument("--dataset_version", default="0.1.0", help="Version of the child dataset.")
    parser.add_argument("--window_samples", type=int, default=None,
                        help="Window length in samples (default: the profile's).")
    parser.add_argument("--max_records", type=int, default=None, help="Cap on records (for smoke tests).")
    args = parser.parse_args()
    require_timenet()

    from timenet.reader import TimeFReader

    from integrations.timenet.child import child_metadata, write_child
    from integrations.timenet.source import iter_windows

    parent_dir = Path(args.parent).resolve()
    registry = Path(args.registry).resolve() if args.registry else parent_dir.parents[2]
    profile = PROFILES[args.profile]
    window_samples = args.window_samples or profile.window_samples

    with TimeFReader.open(parent_dir, sources_root=registry) as parent:
        meta = parent.metadata
        config = profile.config(parent)
        annotator = profile.annotator(config)
        skipped: Counter = Counter()
        windows = []
        for window in iter_windows(parent, config, dataset_id=meta.dataset_id, window_samples=window_samples,
                                   max_records=args.max_records, skipped=skipped,
                                   windows=profile.windows):
            window.recording.annotations.extend(annotator.annotate(window.recording))
            windows.append(window)
        n_captions = sum(len(w.recording.annotations) for w in windows)
        print(f"Captioned {len(windows)} windows, {n_captions} annotations; skipped: {dict(skipped) or 'nothing'}")

        metadata = child_metadata(meta, dataset_id=args.dataset_id or f"{meta.dataset_id}-timecap",
                                  dataset_version=args.dataset_version)
        child_dir = write_child(parent, windows, metadata=metadata, path=registry)
    print(f"Wrote captions-only child dataset to {child_dir}" if child_dir else "Nothing to write")


if __name__ == "__main__":
    main()
