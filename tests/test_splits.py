#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""The split file restricts both MHC datasets to the listed users."""
from __future__ import annotations

import json

import pytest

from mhc.dataset import MHCDataset
from mhc_weekly.dataset import WeeklyMHCDataset

DATASETS = {"daily": MHCDataset, "weekly": WeeklyMHCDataset}


def _split_file(tmp_path, train):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": train, "validation": [], "test": []}))
    return str(path)


@pytest.mark.parametrize("variant", DATASETS)
def test_split_file_keeps_only_listed_users(synthetic_datasets, tmp_path, variant):
    cls, dataset_dir = DATASETS[variant], str(synthetic_datasets[variant])
    everyone = cls(dataset_dir=dataset_dir)
    user = sorted(set(everyone.ds["user_id"]))[0]
    kept = cls(dataset_dir=dataset_dir, split_file=_split_file(tmp_path, [user]))
    assert set(kept.ds["user_id"]) == {user}
    assert len(kept) == sum(1 for u in everyone.ds["user_id"] if u == user)


@pytest.mark.parametrize("variant", DATASETS)
def test_empty_split_keeps_nothing(synthetic_datasets, tmp_path, variant):
    cls = DATASETS[variant]
    assert len(cls(dataset_dir=str(synthetic_datasets[variant]), split_file=_split_file(tmp_path, []))) == 0
