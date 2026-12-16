#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Convert TimeCap captions to TimeNet annotations and back.

- Each caption becomes one TimeNet ``Annotation`` with the caption text as
  value and its ``caption_type`` and ``label`` in the content metadata. The
  key names the caption type and span kind (``caption_key``), because TimeNet
  allows one span kind per key.
- The occurrence metadata keeps what is needed to rebuild the caption without
  the signals: the TimeCap ``row_id`` of the captioned window, the caption's
  position (``caption_index``), the exact ``channel_idxs``, the window's
  first sample time and sampling period, and the caption level
  (``timecap_level``) when the profile has several.
- Windows become TimeNet spans in microseconds on the record's timeline:
  ``TimeInterval`` for a span and ``TimePoint`` for an instant (a single
  spike). TimeNet intervals are half-open, ``[start, end)``. TimeCap
  structural captions store the last sample *included* as the window end,
  while all other caption types store the first sample after it, so
  structural spans are written with ``end + 1``. The convention is recorded
  per occurrence in ``timecap_window_end`` and undone on read.
"""
from __future__ import annotations

from typing import Any

from timef.schema import Annotation

CAPTION_INDEX = "caption_index"
CHANNEL_IDXS = "channel_idxs"
ROW_ID = "timecap_row_id"
WINDOW_START_US = "timecap_window_start_us"
PERIOD_US = "timecap_period_us"
WINDOW_END = "timecap_window_end"
LEVEL = "timecap_level"
LABEL = "label"
CAPTION_TYPE = "caption_type"

# Caption types whose window end is the last sample included (see module docs).
_INCLUSIVE_END_CAPTION_TYPES = frozenset({"structural"})


def require_timenet() -> None:
    """Fail with an install hint when the optional ``timenet`` package is missing."""
    try:
        import timenet  # noqa: F401
    except ImportError:
        raise ImportError(
            "The TimeNet integration needs the optional timenet package: "
            "pip install -r integrations/timenet/requirements.txt"
        ) from None


def caption_key(caption_type: str, span: Any) -> str:
    """Annotation key of a caption, e.g. ``structural_interval``.

    TimeNet requires one span kind per annotation key across a dataset, and
    structural captions mix intervals (trends, spike series) with points
    (single spikes), so the key names both. The caption type itself is
    stored in the content metadata.
    """
    if span is None:
        kind = "static"
    elif hasattr(span, "end_us"):
        kind = "interval"
    else:
        kind = "point"
    return f"{caption_type}_{kind}"


def caption_to_annotation(caption: Annotation, *, caption_index: int, row_id: str,
                          window_start_us: int, period_us: int, level: str | None = None):
    """The TimeNet annotation for one caption of the window that starts at ``window_start_us``."""
    from timenet.types import Annotation as TimeNetAnnotation
    from timenet.types import TimeInterval, TimePoint

    occurrence: dict[str, Any] = {
        ROW_ID: row_id,
        CAPTION_INDEX: caption_index,
        CHANNEL_IDXS: [int(idx) for idx in caption.channel_idxs],
        WINDOW_START_US: int(window_start_us),
        PERIOD_US: int(period_us),
    }
    if level is not None:
        occurrence[LEVEL] = level
    span = None
    if caption.window is not None:
        start, end = (int(v) for v in caption.window)
        inclusive = caption.caption_type in _INCLUSIVE_END_CAPTION_TYPES
        occurrence[WINDOW_END] = "inclusive" if inclusive else "exclusive"
        start_us = window_start_us + start * period_us
        if start == end:
            span = TimePoint(start_us=start_us)
        else:
            span = TimeInterval(start_us=start_us, end_us=window_start_us + (end + int(inclusive)) * period_us)
    content_metadata: dict[str, Any] = {CAPTION_TYPE: caption.caption_type}
    if caption.label is not None:
        content_metadata[LABEL] = caption.label
    return TimeNetAnnotation(
        key=caption_key(caption.caption_type, span),
        value=caption.text,
        span=span,
        metadata=content_metadata,
        occurrence_metadata=occurrence,
    )


def is_caption(occurrence_metadata: dict[str, Any]) -> bool:
    """Whether an annotation occurrence was written by TimeCap."""
    return ROW_ID in occurrence_metadata and CAPTION_INDEX in occurrence_metadata


def annotation_to_caption(*, text: str, span_type: str, start_us: int | None, end_us: int | None,
                          content_metadata: dict[str, Any], occurrence_metadata: dict[str, Any]) -> Annotation:
    """Rebuild a TimeCap caption from one stored annotation occurrence."""
    window = None
    if span_type != "static":
        origin, period = occurrence_metadata[WINDOW_START_US], occurrence_metadata[PERIOD_US]
        start = (start_us - origin) // period
        if span_type == "point":
            window = (start, start)
        else:
            end = (end_us - origin) // period
            window = (start, end - 1) if occurrence_metadata.get(WINDOW_END) == "inclusive" else (start, end)
    return Annotation(
        caption_type=content_metadata[CAPTION_TYPE],
        text=text,
        channel_idxs=tuple(occurrence_metadata[CHANNEL_IDXS]),
        window=window,
        label=content_metadata.get(LABEL),
    )
