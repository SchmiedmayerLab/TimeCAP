#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Summarize the signals of a TimeNet dataset and suggest caption families for each.

Needs the optional timenet package: pip install -r integrations/timenet/requirements.txt

Usage:
    python scripts/inspect_timenet.py <registry>/<org>/<name>/<version>
    python scripts/inspect_timenet.py <version_dir> --max_records 200 --json summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integrations.timenet.captions import require_timenet  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Summarize the signals of a TimeNet dataset.")
    parser.add_argument("dataset", help="Version directory of the TimeNet dataset.")
    parser.add_argument("--registry", default=None,
                        help="Registry root that holds the dataset (default: three levels above it).")
    parser.add_argument("--max_records", type=int, default=50, help="Records to sample.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the record sample.")
    parser.add_argument("--json", default=None, help="Also write the summary as JSON to this file.")
    args = parser.parse_args()
    require_timenet()

    from timenet.reader import TimeFReader

    from integrations.timenet.summary import format_summary, summarize

    dataset_dir = Path(args.dataset).resolve()
    registry = Path(args.registry).resolve() if args.registry else dataset_dir.parents[2]
    with TimeFReader.open(dataset_dir, sources_root=registry) as reader:
        summary = summarize(reader, max_records=args.max_records, seed=args.seed)
    print(format_summary(summary))
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
