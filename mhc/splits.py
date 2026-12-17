#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Restrict an MHC dataset to the users of a canonical split file."""
from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.compute as pc


def keep_split_users(ds, split_file: str):
    """Keep only the rows of users in the train, validation or test split of ``split_file``."""
    with open(split_file) as f:
        splits = json.load(f)
    allowed_users = (
        set(splits["train"]) | set(splits["validation"]) | set(splits["test"])
    )
    if not allowed_users:
        return ds.select([])
    col = ds.data.column("user_id")
    mask = pc.is_in(col, value_set=pa.array(sorted(allowed_users), type=col.type))
    indices = [i for i, m in enumerate(mask.to_pylist()) if m]
    return ds.select(indices)
