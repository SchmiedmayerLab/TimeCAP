#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Write TimeCap captions as a TimeNet child dataset, and read them back.

The child names the captioned dataset as its parent and imports the parent's
records, so its signals point at the parent's stored values. Writing the child
stores only the captions and metadata: the parent's value files stay where
they are, pinned by size and checksum in the child's manifest. Reading the
child therefore needs the parent in the same registry, and gives the parent's
signals with TimeCap's captions attached. A child of a restricted parent is
itself restricted.
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from integrations.timenet.captions import (
    CAPTION_INDEX,
    ROW_ID,
    annotation_to_caption,
    caption_to_annotation,
    is_caption,
)
from integrations.timenet.source import Window
from timef.schema import Annotation

PARENT_ALIAS = "source"


def child_metadata(parent_metadata, *, dataset_id: str, dataset_version: str,
                   overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Card fields of the child, taken from the parent's card unless ``overrides`` sets them."""
    parent_ref = f"{parent_metadata.dataset_id}@{parent_metadata.dataset_version}"
    fields: dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "name": f"{parent_metadata.name} (TimeCap captions)",
        "description": f"TimeCap captions of {parent_ref}. The signals stay in the parent dataset.",
        "license": parent_metadata.license,
        "license_url": parent_metadata.license_url,
        "access": parent_metadata.access,
        "access_url": parent_metadata.access_url,
        "parents": {PARENT_ALIAS: parent_ref},
    }
    fields.update(overrides or {})
    return {key: value for key, value in fields.items() if value is not None}


def write_child(parent, windows: Iterable[Window], *, metadata: Mapping[str, Any], path: Path) -> Path | None:
    """Write the captions of ``windows`` as a child of ``parent`` (an open ``TimeFReader``).

    ``path`` is the registry root to write under; it must also hold the parent,
    or the child cannot be read. Returns the child's version directory, or
    ``None`` when there are no windows.
    """
    from timenet.dataset import TimeFDataset
    from timenet.types import DatasetMetadata

    by_record: dict[int, list[Window]] = defaultdict(list)
    for window in windows:
        by_record[window.record_id].append(window)
    if not by_record:
        return None

    child = TimeFDataset(metadata=DatasetMetadata(**metadata))
    imported = child.import_from(parent, alias=PARENT_ALIAS, records=sorted(by_record))
    for record_id, record_windows in by_record.items():
        record = imported.records[record_id]
        by_name = {signal.name: signal for signal in record.signals}
        for window in record_windows:
            recording = window.recording
            for caption_index, caption in enumerate(recording.annotations):
                content = caption_to_annotation(
                    caption, caption_index=caption_index, row_id=recording.row_id,
                    window_start_us=window.start_us, period_us=window.period_us, level=window.level,
                )
                signal_names = window.signal_names or recording.channel_names
                owners = [by_name.get(signal_names[idx]) for idx in caption.channel_idxs]
                owners = [owner for owner in owners if owner is not None] or [record]
                # One occurrence per distinct owner (two channels can come from one signal);
                # channel_idxs keeps duplicates and order.
                for owner in {id(owner): owner for owner in owners}.values():
                    owner.annotate(content)
    return child.write(path=Path(path))


def read_captions(child_dir: Path, *, sources_root: Path) -> dict[str, list[Annotation]]:
    """The TimeCap captions stored in a child dataset, by ``row_id`` in caption order."""
    from timenet.reader import TimeFReader

    with TimeFReader.open(child_dir, sources_root=sources_root) as reader:
        rows = reader.read_annotation_table().to_pylist()
    captions: dict[str, dict[int, Annotation]] = defaultdict(dict)
    for row in rows:
        occurrence = json.loads(row["metadata"]) if row["metadata"] else {}
        if not is_caption(occurrence):
            continue
        by_index = captions[occurrence[ROW_ID]]
        if occurrence[CAPTION_INDEX] in by_index:
            continue  # the same caption on another of its channels
        by_index[occurrence[CAPTION_INDEX]] = annotation_to_caption(
            text=row["text_value"], span_type=row["span_type"], start_us=row["start_us"], end_us=row["end_us"],
            content_metadata=json.loads(row["content_metadata"]), occurrence_metadata=occurrence,
        )
    return {row_id: [by_index[i] for i in sorted(by_index)] for row_id, by_index in captions.items()}
