#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""What the caption export scripts share: row selection options and the export run."""
from __future__ import annotations

import argparse
from pathlib import Path

from tqdm.auto import tqdm

from exporters.lean import write_caption_result
from timef.schema import CaptionResult


def add_row_args(parser: argparse.ArgumentParser) -> None:
    """Add the row selection options: --max_rows, --min_active_channels, --start and --end."""
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Cap on rows (for smoke tests).")
    parser.add_argument("--min_active_channels", type=int, default=0,
                        help="Drop rows with fewer active channels (0 = keep all).")
    parser.add_argument("--start", type=int, default=0,
                        help="Start index (for sharded runs).")
    parser.add_argument("--end", type=int, default=None,
                        help="End index exclusive (for sharded runs).")


def run_export(dataset, transformer, annotator, args: argparse.Namespace, *,
               abort_on_failure: bool = False) -> None:
    """Caption the selected rows of ``dataset`` and write them as lean shards to ``args.out``.

    A row that fails is left out and counted. With ``abort_on_failure``, any
    failed row stops the export before anything is written. Rows with fewer
    than ``args.min_active_channels`` active channels are dropped.
    """
    n_total = len(dataset)
    start = args.start
    end = min(args.end if args.end is not None else n_total, n_total)
    if args.max_rows is not None:
        end = min(end, start + args.max_rows)

    print(f"Dataset size: {n_total}; processing rows [{start}, {end})")

    result = CaptionResult()
    failed: list[int] = []

    pbar = tqdm(range(start, end), desc="Captioning", dynamic_ncols=True)
    for i in pbar:
        try:
            row = transformer.transform_row(dataset[i])
            row.annotations.extend(annotator.annotate(row))
            result.rows.append(row)
        except Exception as exc:
            failed.append(i)
            pbar.set_postfix(failed=len(failed), last_err=type(exc).__name__)

    print(f"Captioned {len(result.rows)} rows, "
          f"{sum(len(r.annotations) for r in result.rows)} annotations, "
          f"{len(failed)} failed")

    if failed and abort_on_failure:
        preview = ", ".join(str(i) for i in failed[:10])
        raise RuntimeError(
            f"Aborting export because {len(failed)} rows failed "
            f"(first failed indices: {preview})"
        )

    if args.min_active_channels > 0:
        before = len(result.rows)
        result = CaptionResult(
            rows=[r for r in result.iter_rows()
                  if r.active_channel_count() >= args.min_active_channels]
        )
        print(f"Filtered (>= {args.min_active_channels} channels): "
              f"{before} -> {len(result.rows)} rows")

    out = Path(args.out)
    write_caption_result(result, out)
    print(f"Wrote shards to {out}")
