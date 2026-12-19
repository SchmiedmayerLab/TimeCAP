#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Preview a caption profile on a sample of a TimeNet dataset before captioning all of it.

Captions the windows of a random sample of records and writes to ``out_dir``:

- ``stats.md`` and ``stats.json``: for each level, channel and caption type,
  the share of windows with at least one caption and the mean count per
  window. Too many or too few captions per window usually means a threshold
  to change.
- ``example_<n>.png``: example windows drawn with ``visualizer.plot_row``,
  each caption numbered and its window marked on its channels, and every
  spike the channel's detectors found marked with a red triangle. Examples mix
  random windows, the windows with the most structural captions, and windows
  with data but no structural caption, so that misses show up as well as
  false detections. Every level gets its share of the examples.
- ``examples.md``: the numbered captions of each example, to discuss by number.

Nothing is written to the TimeNet registry.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from integrations.timenet.profiles import Profile, caption_windows
from integrations.timenet.source import UNIT_US, Window

CAPTION_TYPES = ("statistical", "structural", "semantic", "cross_channel")


def preview(reader, profile: Profile, out_dir: Path, *, dataset_id: str, n_examples: int = 8,
            stats_records: int = 100, seed: int = 0, level: str | None = None,
            record_ids: list[int] | None = None) -> dict[str, Any]:
    """Caption a sample of ``reader`` with ``profile`` and write stats and example plots to ``out_dir``."""
    levels = profile.levels_for(reader)
    if level is not None:
        picked = tuple(lv for lv in levels if lv.name == level)
        if not picked:
            raise ValueError(f"no level {level!r}; the profile has {[lv.name for lv in levels]}")
        levels = picked
    profile = replace(profile, levels=levels, auto_levels=None)
    rng = np.random.default_rng(seed)
    if record_ids is None:
        ids = list(reader.record_ids())
        picked = rng.choice(len(ids), size=min(stats_records, len(ids)), replace=False) if ids else []
        record_ids = [ids[i] for i in sorted(picked)]
    windows = list(caption_windows(reader, profile, dataset_id=dataset_id, record_ids=record_ids))
    configs = {level.name: level.config(reader) for level in profile.levels}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = caption_stats(windows)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    (out_dir / "stats.md").write_text(format_stats(stats))

    by_level: dict[str | None, list[Window]] = defaultdict(list)
    for window in windows:
        by_level[window.level].append(window)
    per_level = max(2, n_examples // max(len(by_level), 1))
    examples = [example for level, level_windows in by_level.items()
                for example in pick_examples(level_windows, per_level, rng,
                                             frozenset(configs[level].detectors))]
    lines = ["# Example windows", "",
             "Numbers match the numbers on the plots. Give feedback by number, e.g. \"3 is not a real spike\".", ""]
    for n, (window, why) in enumerate(examples):
        image = f"example_{n}.png"
        _plot(window, out_dir / image, detected_spikes(window, configs[window.level]))
        lines += [f"## Example {n}: `{window.recording.row_id}` ({why})", "", f"![]({image})", ""]
        for k, caption in enumerate(window.recording.annotations):
            channels = ", ".join(window.recording.channel_names[i] for i in dict.fromkeys(caption.channel_idxs))
            where = "" if caption.window is None else f" at {caption.window[0]}-{caption.window[1]}"
            lines.append(f"{k}. [{caption.caption_type}] ({channels}{where}) {caption.text}")
        lines.append("")
    (out_dir / "examples.md").write_text("\n".join(lines))
    return {"windows": len(windows), "records": len(record_ids), "examples": len(examples), "stats": stats}


def caption_stats(windows: list[Window]) -> dict[str, Any]:
    """Per level and channel: windows with data, and per caption type the share and mean count of captions."""
    by_level: dict[str, list[Window]] = defaultdict(list)
    for window in windows:
        by_level[window.level or "default"].append(window)
    out: dict[str, Any] = {}
    for level, level_windows in by_level.items():
        names = level_windows[0].recording.channel_names
        counts = {name: {t: [] for t in CAPTION_TYPES} for name in names}
        with_data = Counter()
        for window in level_windows:
            recording = window.recording
            per = {name: Counter() for name in names}
            for caption in recording.annotations:
                for idx in dict.fromkeys(caption.channel_idxs):
                    per[names[idx]][caption.caption_type] += 1
            for idx, name in enumerate(names):
                if recording.has_any_data[idx]:
                    with_data[name] += 1
                    for t in CAPTION_TYPES:
                        counts[name][t].append(per[name][t])
        out[level] = {
            "windows": len(level_windows),
            "period": _unit(level_windows[0].period_us),
            "channels": {
                name: {
                    "windows_with_data": with_data[name],
                    **{t: {"share": round(float(np.mean(np.array(c) > 0)), 3), "mean": round(float(np.mean(c)), 2)}
                       for t, c in counts[name].items() if c and any(c)},
                }
                for name in names
            },
        }
    return out


def format_stats(stats: dict[str, Any]) -> str:
    lines = ["# Caption statistics", "",
             "Share = windows with at least one caption of that type, among windows where the channel has data.", ""]
    for level, s in stats.items():
        lines += [f"## Level {level}: {s['windows']} windows, one sample per {s['period']}", "",
                  "| channel | windows with data | " + " | ".join(CAPTION_TYPES) + " |",
                  "|---|---|" + "---|" * len(CAPTION_TYPES)]
        for name, c in s["channels"].items():
            cells = [f"{c[t]['share']:.0%} (mean {c[t]['mean']})" if t in c else "-" for t in CAPTION_TYPES]
            lines.append(f"| {name} | {c['windows_with_data']} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def pick_examples(windows: list[Window], n: int, rng,
                  structural_channels: frozenset[str] | None = None) -> list[tuple[Window, str]]:
    """Random windows, the windows with the most structural captions, and windows with data but none.

    "With data" counts only ``structural_channels`` (the channels with
    detectors) when given, so a window whose only data is an event channel
    that is off all the time is not shown as a miss.
    """
    if not windows or n <= 0:
        return []

    def n_structural(window: Window) -> int:
        return sum(c.caption_type == "structural" for c in window.recording.annotations)

    chosen: dict[int, str] = {}
    order = rng.permutation(len(windows))
    for i in order[: max(1, n // 2)]:
        chosen[int(i)] = "random"
    busiest = sorted(range(len(windows)), key=lambda i: (-n_structural(windows[i]), i))
    for i in busiest[: max(1, n // 4)]:
        if n_structural(windows[i]):
            chosen.setdefault(i, "most structural captions")
    def has_structural_data(window: Window) -> bool:
        recording = window.recording
        return any(has and (structural_channels is None or name in structural_channels)
                   for name, has in zip(recording.channel_names, recording.has_any_data))

    quiet = [int(i) for i in order
             if int(i) not in chosen and n_structural(windows[i]) == 0 and has_structural_data(windows[i])]
    for i in quiet[: max(1, n // 4)]:
        chosen.setdefault(i, "data but no structural caption")
    for i in order:
        if len(chosen) >= n:
            break
        chosen.setdefault(int(i), "random")
    return [(windows[i], why) for i, why in sorted(chosen.items())][:n]


def detected_spikes(window: Window, config) -> dict[int, list[int]]:
    """Every spike position the channel's detectors find in the window, by channel index."""
    found: dict[int, list[int]] = {}
    for idx, name in enumerate(window.recording.channel_names):
        for detector in config.detectors.get(name, []):
            for result in detector.detect(window.recording.values[idx]):
                if result.spike_minutes:
                    found.setdefault(idx, []).extend(result.spike_minutes)
    return found


def _unit(period_us: int) -> str:
    """``"minute"`` for a minute grid, ``"10-millisecond step"`` for a grid of 10 ms."""
    for unit, size in reversed(UNIT_US.items()):
        if period_us % size == 0:
            step = period_us // size
            return unit[:-1] if step == 1 else f"{step}-{unit[:-1]} step"
    return f"{period_us} us"


def _plot(window: Window, path: Path, markers: dict[int, list[int]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from visualizer import plot_row

    n = len(window.recording.channel_names)
    level = f", level {window.level}" if window.level else ""
    plot_row(window.recording, save_path=str(path), n_cols=1 if n <= 3 else 2 if n <= 8 else 3,
             mark_windows=True, time_label=f"Time ({_unit(window.period_us)}s)", xtick_step=None,
             title=f"{window.recording.row_id}{level}", markers=markers)
