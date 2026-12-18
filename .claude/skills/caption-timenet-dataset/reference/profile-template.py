"""Caption profile for <DATASET>: <one line on what is captioned>.

Made with the caption-timenet-dataset skill; the reasons for each setting
are in decisions.md next to this file.

Run:
    python scripts/preview_timenet_captions.py <version_dir> --profile <this file>:PROFILE --out <dir>
    python scripts/caption_timenet.py <version_dir> --profile <this file>:PROFILE --dataset_id <id>
"""
from __future__ import annotations

from aggregators import NonZeroAggregator  # noqa: F401  (statistics without zeros)
from annotator import Annotator
from detectors.spike import SpikeDetector
from detectors.trend import TrendDetector
from extractors import ChannelConfig
from extractors.semantic import SemanticExtractor  # noqa: F401  (event channels)
from extractors.statistical import StatisticalExtractor
from extractors.structural import StructuralExtractor
from integrations.timenet.profiles import Level, Profile, templates_for
from integrations.timenet.source import ChannelSource

# ---------------------------------------------------------------------------
# Level 1: <what, at what resolution, in what windows>
# ---------------------------------------------------------------------------
LEVEL1_UNIT = "minutes"  # grid: milliseconds, seconds, minutes, hours or days, optionally with a step: "10 milliseconds"


def level1_config(_reader) -> ChannelConfig:
    return ChannelConfig(
        # Channel names. A channel named like a signal reads that signal;
        # other names need an entry in LEVEL1_SOURCES.
        names=["heart_rate", "steps"],
        # name -> (display name, unit, decimals); every continuous channel needs one.
        meta={
            "heart_rate": ("heart rate", "bpm", 0),
            "steps": ("steps", "steps", 0),
        },
        continuous=frozenset({"heart_rate", "steps"}),
        detectors={
            # Start from the suggestions in summary.json; tune in the preview loop.
            "heart_rate": [TrendDetector(), SpikeDetector(min_prominence=10.0, min_distance=5, top_k=3)],
            "steps": [SpikeDetector(min_height=100.0, min_distance=10, top_k=4)],
        },
        # Event channels for semantic captions, e.g. {"activity": frozenset({"walking"})}.
        groups={},
        # Statistics that should ignore zeros, e.g. {"heart_rate": NonZeroAggregator()}.
        aggregators={},
        time_unit=LEVEL1_UNIT,
        templates_path=templates_for(LEVEL1_UNIT),
    )


# Only for channels that are not simply the signal of the same name, or that
# must be aggregated from a finer signal: ChannelSource(<signal>, "mean" | "sum" | "min" | "max").
LEVEL1_SOURCES: dict[str, ChannelSource] = {
    # "steps": ChannelSource("steps", "sum"),
}


def level1_annotator(config: ChannelConfig) -> Annotator:
    return Annotator([
        StatisticalExtractor(config),
        StructuralExtractor(config),
        # SemanticExtractor(config, min_minutes=5),
    ])


PROFILE = Profile(
    "<DATASET>: <one line, shown in --help>",
    (
        # window_samples: samples per caption window (1440 = a day of minutes), None = whole record.
        # name: required when there is more than one level; it goes into every row_id.
        Level(level1_config, level1_annotator, window_samples=1440, name=None, sources=LEVEL1_SOURCES),
        # Level(level2_config, level2_annotator, window_samples=24, name="hours", sources=LEVEL2_SOURCES),
    ),
)
