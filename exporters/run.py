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
import json
from pathlib import Path

from tqdm.auto import tqdm

from exporters.lean import write_caption_result
from timef.schema import CaptionResult


FAILED_ROWS_FILE = "failed_rows.jsonl"


def add_row_args(parser: argparse.ArgumentParser) -> None:
    """Add the row options: --max_rows, --min_active_channels, --start, --end and --allow_failures."""
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Cap on rows (for smoke tests).")
    parser.add_argument("--min_active_channels", type=int, default=0,
                        help="Drop rows with fewer active channels (0 = keep all).")
    parser.add_argument("--start", type=int, default=0,
                        help="Start index (for sharded runs).")
    parser.add_argument("--end", type=int, default=None,
                        help="End index exclusive (for sharded runs).")
    parser.add_argument("--allow_failures", action="store_true",
                        help=f"Skip rows that fail instead of stopping. Each skipped row is logged "
                             f"with its error to <out>/{FAILED_ROWS_FILE}.")


def run_export(dataset, transformer, annotator, args: argparse.Namespace) -> None:
    """Caption the selected rows of ``dataset`` and write them as lean shards to ``args.out``.

    A row that fails stops the export before anything is written. With
    ``args.allow_failures``, failed rows are left out instead, and each one is
    written with its error to ``FAILED_ROWS_FILE`` next to the shards. Rows
    with fewer than ``args.min_active_channels`` active channels are dropped.
    Shards and a failure log left in ``args.out`` by an earlier run are
    removed before writing, so they cannot mix with this run's output.
    """
    n_total = len(dataset)
    start = args.start
    end = min(args.end if args.end is not None else n_total, n_total)
    if args.max_rows is not None:
        end = min(end, start + args.max_rows)

    print(f"Dataset size: {n_total}; processing rows [{start}, {end})")

    result = CaptionResult()
    failed: list[dict] = []

    pbar = tqdm(range(start, end), desc="Captioning", dynamic_ncols=True)
    for i in pbar:
        try:
            row = transformer.transform_row(dataset[i])
            row.annotations.extend(annotator.annotate(row))
            result.rows.append(row)
        except Exception as exc:
            failed.append({"row": i, "error": f"{type(exc).__name__}: {exc}"})
            pbar.set_postfix(failed=len(failed), last_err=type(exc).__name__)

    print(f"Captioned {len(result.rows)} rows, "
          f"{sum(len(r.annotations) for r in result.rows)} annotations, "
          f"{len(failed)} failed")

    if failed and not args.allow_failures:
        preview = ", ".join(str(f["row"]) for f in failed[:10])
        raise RuntimeError(
            f"Aborting export because {len(failed)} rows failed "
            f"(first failed indices: {preview}; first error: {failed[0]['error']}). "
            f"Rerun with --allow_failures to skip them."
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
    _remove_earlier_output(out)
    write_caption_result(result, out)
    print(f"Wrote shards to {out}")
    if failed:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / FAILED_ROWS_FILE, "w") as f:
            for failure in failed:
                f.write(json.dumps(failure) + "\n")
        print(f"Skipped {len(failed)} failed rows; see {out / FAILED_ROWS_FILE}")


def _remove_earlier_output(out: Path) -> None:
    """Delete the shards and failure log an earlier export wrote to ``out``; leave other files alone."""
    if not out.is_dir():
        return
    for stale in [*out.glob("recordings_*.arrow"), out / FAILED_ROWS_FILE]:
        stale.unlink(missing_ok=True)
