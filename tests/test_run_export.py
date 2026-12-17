#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""How the shared export run handles rows that fail."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from exporters.run import FAILED_ROWS_FILE, add_row_args, run_export
from snapshot_utils import read_lean_export
from timef.schema import Recording


class _Transformer:
    """Turns row ``i`` into a one-channel recording; row 1 fails."""

    def transform_row(self, i: int) -> Recording:
        if i == 1:
            raise ValueError("bad row")
        return Recording(
            row_id=f"row-{i}", user_id="u", date="2026-01-01", values=np.zeros((1, 4), np.float32),
            channel_names=("x",), display_names=("x",), units=(None,),
            has_any_data=np.ones(1, bool), channel_variance=np.zeros(1, np.float32),
        )


class _Annotator:
    def annotate(self, row: Recording) -> list:
        return []


def _args(out, *extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    add_row_args(parser)
    return parser.parse_args(["--out", str(out), *extra])


def test_failed_row_stops_the_export(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match=r"1 rows failed .*ValueError: bad row.*--allow_failures"):
        run_export([0, 1, 2], _Transformer(), _Annotator(), _args(out))
    assert not out.exists()


def test_allow_failures_skips_and_logs_failed_rows(tmp_path):
    out = tmp_path / "out"
    run_export([0, 1, 2], _Transformer(), _Annotator(), _args(out, "--allow_failures"))
    assert [row["row_id"] for row in read_lean_export(out)] == ["row-0", "row-2"]
    logged = [json.loads(line) for line in (out / FAILED_ROWS_FILE).read_text().splitlines()]
    assert logged == [{"row": 1, "error": "ValueError: bad row"}]


def test_no_failures_writes_no_log(tmp_path):
    out = tmp_path / "out"
    run_export([0, 2], _Transformer(), _Annotator(), _args(out, "--allow_failures"))
    assert not (out / FAILED_ROWS_FILE).exists()


def test_rerun_removes_output_of_an_earlier_run(tmp_path):
    out = tmp_path / "out"
    run_export([0, 1, 2], _Transformer(), _Annotator(), _args(out, "--allow_failures"))
    (out / "recordings_0001.arrow").write_bytes(b"left from a bigger run")
    (out / "notes.txt").write_text("not ours")
    run_export([0, 2], _Transformer(), _Annotator(), _args(out))
    assert not (out / FAILED_ROWS_FILE).exists()
    assert not (out / "recordings_0001.arrow").exists()
    assert (out / "notes.txt").exists()
    assert [row["row_id"] for row in read_lean_export(out)] == ["row-0", "row-2"]
