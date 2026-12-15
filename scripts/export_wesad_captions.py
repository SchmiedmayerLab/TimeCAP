#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Run the WESAD annotation pipeline over a stored dataset and write lean Arrow shards.

Usage:
    python scripts/export_wesad_captions.py --out exports/wesad_full
    python scripts/export_wesad_captions.py --out exports/wesad_test --max_rows 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running from repo root or scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exporters.run import add_row_args, run_export
from wesad.annotator import build_annotator


def _build_wesad(dataset_dir: str | None):
    from wesad.constants import WESAD_CHANNEL_CONFIG
    from wesad.dataset import WESADDataset
    from wesad.transformer import WESADTransformer

    dataset = WESADDataset(dataset_dir=dataset_dir) if dataset_dir else WESADDataset()
    return dataset, WESADTransformer(), WESAD_CHANNEL_CONFIG


def main():
    parser = argparse.ArgumentParser(description="Export WESAD caption shards from a stored dataset.")
    parser.add_argument("--out", default="exports/wesad_full",
                        help="Output directory for Arrow shards.")
    parser.add_argument("--wesad-dataset-dir", "--wesad_dataset_dir", dest="wesad_dataset_dir", default=None,
                        help="Optional override path for the stored WESAD timef dataset.")
    add_row_args(parser)
    args = parser.parse_args()

    dataset, transformer, channel_config = _build_wesad(args.wesad_dataset_dir)

    annotator = build_annotator(channel_config)

    run_export(dataset, transformer, annotator, args, abort_on_failure=True)


if __name__ == "__main__":
    main()
