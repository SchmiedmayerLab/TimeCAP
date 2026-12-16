#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Caption a sample of a TimeNet dataset with a profile and draw example windows, without writing anything back.

Writes stats.md, examples.md and example_<n>.png to --out. Use it to tune a
profile, then caption the whole dataset with scripts/caption_timenet.py.
Needs the optional timenet package: pip install -r integrations/timenet/requirements.txt

Usage:
    python scripts/preview_timenet_captions.py <version_dir> --profile my_profile.py:PROFILE --out review/round1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integrations.timenet.captions import require_timenet  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Preview the captions of a profile on a sample of a TimeNet dataset.")
    parser.add_argument("dataset", help="Version directory of the TimeNet dataset.")
    parser.add_argument("--profile", default="generic", help="Built-in profile name, or <file.py|module>:<NAME>.")
    parser.add_argument("--out", required=True, help="Directory for stats.md, examples.md and the plots.")
    parser.add_argument("--registry", default=None,
                        help="Registry root that holds the dataset (default: three levels above it).")
    parser.add_argument("--examples", type=int, default=8, help="Example windows to draw.")
    parser.add_argument("--stats_records", type=int, default=100, help="Records to caption for the statistics.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the record and example sample.")
    parser.add_argument("--level", default=None, help="Only preview this level of the profile.")
    parser.add_argument("--records", default=None, help="Comma-separated record IDs to use instead of a sample.")
    args = parser.parse_args()
    require_timenet()

    from timenet.reader import TimeFReader

    from integrations.timenet.preview import format_stats, preview
    from integrations.timenet.profiles import load_profile

    dataset_dir = Path(args.dataset).resolve()
    registry = Path(args.registry).resolve() if args.registry else dataset_dir.parents[2]
    profile = load_profile(args.profile)
    record_ids = [int(r) for r in args.records.split(",")] if args.records else None
    with TimeFReader.open(dataset_dir, sources_root=registry) as reader:
        result = preview(reader, profile, Path(args.out), dataset_id=reader.metadata.dataset_id,
                         n_examples=args.examples, stats_records=args.stats_records, seed=args.seed,
                         level=args.level, record_ids=record_ids)
    print(format_stats(result["stats"]))
    print(f"Captioned {result['windows']} windows of {result['records']} records; "
          f"drew {result['examples']} examples in {args.out} (see examples.md)")


if __name__ == "__main__":
    main()
