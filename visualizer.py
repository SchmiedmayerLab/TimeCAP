#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import textwrap
from math import ceil

import matplotlib.pyplot as plt
import numpy as np

from timef.schema import Recording


# Overlay colors for windows of each caption type (mark_windows=True).
WINDOW_COLORS = {"structural": "#e07a1f", "semantic": "#2a9d8f", "cross_channel": "#7b2cbf"}


def plot_row(
    row: Recording,
    save_path: str | None = None,
    n_cols: int = 3,
    *,
    mark_windows: bool = False,
    time_label: str = "Time (minutes)",
    xtick_step: int | None = 200,
    title: str | None = None,
    markers: dict[int, list[int]] | None = None,
) -> plt.Figure | None:
    """Plot every channel of ``row`` with its captions below it.

    With ``mark_windows``, each caption is numbered (``[3] ...``) and its window
    is drawn on its channels with the same number: a shaded span, or a line for
    a single sample. ``xtick_step=None`` picks the tick spacing from the
    length. ``title`` replaces the default "user | date" title. ``markers``
    maps channel indices to sample positions to mark, for example each spike a
    detector found.
    """
    channel_names = list(row.channel_names)
    n_channels = len(channel_names)
    data = row.values
    time_minutes = np.arange(data.shape[1])

    def _text(number: int, annotation) -> str:
        return f"[{number}] {annotation.text}" if mark_windows else annotation.text

    semantic_captions = [
        _text(k, annotation) for k, annotation in enumerate(row.annotations)
        if annotation.caption_type == "semantic" and annotation.text
    ]
    channel_captions: dict[str, dict[str, list[str]]] = {name: {} for name in channel_names}

    for k, caption in enumerate(row.annotations):
        if not caption.text or caption.caption_type == "semantic":
            continue
        for idx in caption.channel_idxs:
            name = channel_names[idx]
            channel_captions[name].setdefault(caption.caption_type, []).append(_text(k, caption))

    def _nan_regions(arr: np.ndarray, min_length: int = 30) -> list[tuple[int, int]]:
        regions = []
        in_region = False
        for i, val in enumerate(np.isnan(arr)):
            if val and not in_region:
                start = i
                in_region = True
            elif not val and in_region:
                if i - start >= min_length:
                    regions.append((start, i))
                in_region = False
        if in_region and len(arr) - start >= min_length:
            regions.append((start, len(arr)))
        return regions

    n_rows = ceil(n_channels / n_cols)
    fig, axes_2d = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows), sharex="col", squeeze=False)
    axes = axes_2d.flatten()

    for i, (ax, name) in enumerate(zip(axes[:n_channels], channel_names)):
        valid = ~np.isnan(data[i])
        ax.plot(time_minutes[valid], data[i][valid], linewidth=0.8, color="steelblue")
        for t0, t1 in _nan_regions(data[i]):
            ax.axvspan(t0, t1, color="red", alpha=0.05)
        ax.set_ylabel(name, fontsize=6, rotation=90, ha="right", va="center")
        ax.tick_params(axis="y", labelsize=6)
        ax.tick_params(axis="x", labelsize=6, labelbottom=True)
        ax.set_xlim(0, data.shape[1])

    if mark_windows:
        for k, caption in enumerate(row.annotations):
            if caption.window is None or caption.caption_type not in WINDOW_COLORS:
                continue
            start, end = caption.window
            color = WINDOW_COLORS[caption.caption_type]
            for idx in dict.fromkeys(caption.channel_idxs):
                ax = axes[idx]
                if start == end:
                    ax.axvline(start, color=color, linewidth=1.0, alpha=0.8)
                else:
                    ax.axvspan(start, end, color=color, alpha=0.15)
                ax.text(start, 1.0, str(k), transform=ax.get_xaxis_transform(), fontsize=6, color=color,
                        va="bottom", ha="left", clip_on=False)

    for idx, positions in (markers or {}).items():
        positions = [p for p in positions if 0 <= p < data.shape[1]]
        axes[idx].plot(positions, data[idx][positions], "v", color="#c1121f", markersize=5)

    step = xtick_step or max(1, round(data.shape[1] / 8))
    for col in range(n_cols):
        axes[col].set_xticks(range(0, data.shape[1] + 1, step))

    for ax in axes[n_channels:]:
        ax.set_visible(False)

    bottom_row_indices = {
        (n_channels - 1 - col) // n_cols * n_cols + col
        for col in range(min(n_cols, n_channels))
    }

    for i in range(n_channels):
        ax = axes[i]
        caps = channel_captions.get(channel_names[i], {})
        parts = []
        for ann_type in ("statistical", "structural", "semantic"):
            if ann_type in caps:
                parts.append(textwrap.fill(" ".join(caps[ann_type]), width=80))
        if parts:
            caption_text = "\n".join("\n".join(parts).splitlines()[:10])
            ax.set_xlabel(caption_text, fontsize=6, labelpad=4)
        elif i in bottom_row_indices:
            ax.set_xlabel(time_label)

    fig.suptitle(title if title is not None else f"{row.user_id}  |  {row.date}", fontsize=10, y=1.0)

    if semantic_captions:
        sem_text = textwrap.fill("  ".join(semantic_captions), width=140)
        n_lines = sem_text.count("\n") + 1
        line_height = (7 / 72) / fig.get_size_inches()[1]
        fig.text(0.5, 0.98, sem_text, ha="center", va="top", fontsize=7, style="italic")
        fig.tight_layout(rect=[0, 0, 1, 0.96 - line_height * max(n_lines - 1, 0)])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        return None
    else:
        plt.show()
    return fig


if __name__ == "__main__":
    from mhc.dataset import MHCDataset
    from mhc.transformer import MHCTransformer
    from mhc.constants import MHC_CHANNEL_CONFIG
    from mhc.cross_channel import default_extractor
    from extractors.statistical import StatisticalExtractor
    from extractors.structural import StructuralExtractor
    from annotator import Annotator
    from captionizer import Captionizer

    dataset = MHCDataset(min_wear_pct=90.0)
    annotator = Annotator([
        StatisticalExtractor(MHC_CHANNEL_CONFIG),
        StructuralExtractor(MHC_CHANNEL_CONFIG),
        default_extractor(MHC_CHANNEL_CONFIG),
    ])
    captionizer = Captionizer(dataset, MHCTransformer(), annotator)
    result, _ = captionizer.run(max_rows=1)
    for row in result.iter_rows():
        plot_row(row, save_path="sample_plot.png")
        print("Saved sample_plot.png")
