#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Run the caption pipeline over MHCDataset and write lean Arrow shards.

Usage:
    python scripts/export_captions.py --out exports/lean_full
    python scripts/export_captions.py --out exports/lean_test --max_rows 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running from repo root or scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exporters.run import add_row_args, run_export
from mhc.annotator import build_annotator


def _build_daily(min_wear_pct: float, split_file: str | None):
    from mhc.constants import MHC_CHANNEL_CONFIG
    from mhc.dataset import MHCDataset
    from mhc.transformer import MHCTransformer
    return (
        MHCDataset(min_wear_pct=min_wear_pct, split_file=split_file),
        MHCTransformer(),
        MHC_CHANNEL_CONFIG,
    )


def _build_weekly(min_valid_hours: int, split_file: str | None):
    from mhc_weekly.constants import WEEKLY_CHANNEL_CONFIG
    from mhc_weekly.dataset import WeeklyMHCDataset
    from mhc_weekly.transformer import WeeklyMHCTransformer
    return (
        WeeklyMHCDataset(min_valid_hours=min_valid_hours, split_file=split_file),
        WeeklyMHCTransformer(),
        WEEKLY_CHANNEL_CONFIG,
    )


def main():
    parser = argparse.ArgumentParser(description="Export caption shards from MHC.")
    parser.add_argument("--variant", choices=["daily", "weekly"], default="weekly",
                        help="Which MHC dataset to caption.")
    parser.add_argument("--out", default="exports/lean_full",
                        help="Output directory for Arrow shards.")
    parser.add_argument("--min_wear_pct", type=float, default=0.0,
                        help="(daily) Filter by min wear percent.")
    parser.add_argument("--min_valid_hours", type=int, default=0,
                        help="(weekly) Filter by min valid hours.")
    add_row_args(parser)
    parser.add_argument("--split_file", default=None,
                        help="MHC-benchmark canonical split JSON. When set, "
                             "non-sharable users are dropped at load time.")
    args = parser.parse_args()

    if args.variant == "daily":
        dataset, transformer, channel_config = _build_daily(
            args.min_wear_pct, args.split_file
        )
    else:
        dataset, transformer, channel_config = _build_weekly(
            args.min_valid_hours, args.split_file
        )

    annotator = build_annotator(channel_config)

    run_export(dataset, transformer, annotator, args)


if __name__ == "__main__":
    main()