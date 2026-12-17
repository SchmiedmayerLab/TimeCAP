#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""The tools behind the caption-timenet-dataset skill: signal summary, preview, and the skill's code examples."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_timenet_captions import needs_timenet

SKILL_REFERENCE = REPO_ROOT / ".claude/skills/caption-timenet-dataset/reference"
EXAMPLE = "integrations/timenet/examples/heart_rate_steps.py:PROFILE"


@pytest.fixture(scope="module")
def hr_steps(tmp_path_factory) -> tuple[Path, Path]:
    from timenet_parents import build_hr_steps

    registry = tmp_path_factory.mktemp("timenet_tools")
    return build_hr_steps(registry), registry


def test_profile_template_loads():
    from integrations.timenet.profiles import load_profile

    profile = load_profile(f"{SKILL_REFERENCE / 'profile-template.py'}:PROFILE")
    assert len(profile.levels) == 1


def test_custom_extractor_examples_run():
    import numpy as np

    from extractors import ChannelConfig
    from integrations.timenet.profiles import templates_for
    from timef.schema import Recording

    code = "\n".join(re.findall(r"```python\n(.*?)```", (SKILL_REFERENCE / "custom-extractors.md").read_text(), re.S))
    namespace: dict = {}
    exec(compile(code, "custom-extractors.md", "exec"), namespace)

    config = ChannelConfig(names=["heart_rate"], meta={"heart_rate": ("heart rate", "bpm", 0)},
                           continuous=frozenset({"heart_rate"}), time_unit="minutes",
                           templates_path=templates_for("minutes"))
    values = np.full((1, 60), 70.0, dtype=np.float32)
    values[0, 20:30] = 120.0
    row = Recording(row_id="r", user_id="", date="", values=values, channel_names=("heart_rate",),
                    display_names=("heart rate",), units=("bpm",), has_any_data=np.array([True]),
                    channel_variance=np.array([1.0], dtype=np.float32))
    captions = namespace["StructuralWithSustainedHigh"](config, {"heart_rate": 100.0}, 5).extract(row)
    assert [(c.text, c.window) for c in captions if "stayed above" in c.text] == [
        ("Heart rate stayed above 100 bpm from minute 20 to 30.", (20, 29))]
    assert namespace["NarrowSpikeDetector"](min_height=1.0).min_width == 0.5


@needs_timenet
def test_summary_tells_counts_from_continuous_signals(hr_steps):
    from timenet.reader import TimeFReader

    from integrations.timenet.summary import format_summary, summarize

    dataset_dir, registry = hr_steps
    with TimeFReader.open(dataset_dir, sources_root=registry) as reader:
        summary = summarize(reader)
    signals = summary["signals"]
    assert (signals["heart_rate"]["kind"], signals["heart_rate"]["period"]) == ("continuous", "1 second")
    assert (signals["steps"]["kind"], signals["steps"]["period"]) == ("count", "1 minute")
    assert signals["steps"]["suggestion"]["resample"] == "sum"
    assert signals["heart_rate"]["missing_fraction"] > 0
    assert "heart_rate [continuous]" in format_summary(summary)
    assert not any(signals[n]["scaled_0_1"] or signals[n]["scaled_per_record"] for n in signals)
    assert "warning:" not in format_summary(summary)


def test_within_second_share_tells_waveforms_from_slow_signals():
    import numpy as np

    from integrations.timenet.summary import WAVEFORM_WITHIN_SECOND_SHARE, within_second_share

    t = np.arange(60 * 100) / 100  # one minute at 100 Hz
    breathing = np.sin(2 * np.pi * 0.25 * t)  # 15 breaths a minute
    drift = t / 60
    assert within_second_share(breathing, 100) > WAVEFORM_WITHIN_SECOND_SHARE
    assert within_second_share(drift, 100) < 0.001


@needs_timenet
def test_summary_warns_about_waveforms_and_scaled_values(tmp_path):
    from fractions import Fraction

    import numpy as np
    import pyarrow as pa
    from timenet.dataset import Record, RegularAxis, Signal, Source, TimeFDataset
    from timenet.reader import TimeFReader
    from timenet.types import DatasetMetadata, TimeSeriesSpec

    from integrations.timenet.summary import format_summary, summarize

    dataset = TimeFDataset(metadata=DatasetMetadata(
        dataset_id="timecap-test/waveform", dataset_version="1.0.0", name="Synthetic waveform",
        description="Synthetic signals for the TimeCap tests.", license="MIT",
    ))
    t = np.arange(120 * 100) / 100
    for i in range(3):
        values = {"respiration": (0.5 + 0.4 * np.sin(2 * np.pi * 0.25 * t + i), 10_000),  # 0-1, no unit
                  "worn": ((np.arange(120) % 40 < 30).astype(np.float32), 1_000_000)}  # on/off
        signals = tuple(
            Signal(name=name, time_axis=RegularAxis(period_us=Fraction(period)),
                   spec=TimeSeriesSpec(spec_type=name, name=name, unit_value=None, dtype="float32"),
                   data=pa.array(v.astype(np.float32), type=pa.float32()))
            for name, (v, period) in values.items()
        )
        dataset.add_record(record=Record(sources=(Source(name="belt", signals=signals),),
                                         metadata={"row_id": f"r{i}"}))
    with TimeFReader.open(dataset.write(path=tmp_path)) as reader:
        summary = summarize(reader)
    signals = summary["signals"]
    assert signals["respiration"]["kind"] == "waveform"
    assert signals["respiration"]["suggestion"]["resample"] == "mean"  # 0-1, not centred on zero
    assert signals["respiration"]["scaled_0_1"]
    assert signals["worn"]["kind"] == "event" and not signals["worn"]["scaled_0_1"]
    text = format_summary(summary)
    assert "warning:" in text and "respiration" in text


@needs_timenet
def test_preview_writes_stats_and_examples_of_every_level(hr_steps, tmp_path):
    dataset_dir, _ = hr_steps
    proc = subprocess.run([sys.executable, "scripts/preview_timenet_captions.py", str(dataset_dir),
                           "--profile", EXAMPLE, "--out", str(tmp_path), "--examples", "4"],
                          cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "## Level seconds" in proc.stdout and "## Level hours" in proc.stdout
    examples = (tmp_path / "examples.md").read_text()
    assert ":seconds:" in examples and ("`day0:hours`" in examples or "`day1:hours`" in examples)
    pngs = sorted(p.name for p in tmp_path.glob("example_*.png"))
    assert pngs and len(pngs) == examples.count("![](")
    # Nothing is written to the registry.
    assert not (dataset_dir.parents[1] / "hr-steps-timecap").exists()


@needs_timenet
def test_preview_marks_each_detected_spike(hr_steps):
    from timenet.reader import TimeFReader

    from integrations.timenet.examples.heart_rate_steps import PROFILE
    from integrations.timenet.preview import detected_spikes
    from integrations.timenet.profiles import caption_windows
    from timenet_parents import STEP_HOURS

    dataset_dir, registry = hr_steps
    hours = PROFILE.levels[1]
    with TimeFReader.open(dataset_dir, sources_root=registry) as reader:
        window = next(w for w in caption_windows(reader, PROFILE, dataset_id="x") if w.level == "hours")
        spikes = detected_spikes(window, hours.config(reader))
    assert set(spikes[0]) <= set(STEP_HOURS) and spikes[0]


def test_sparse_amounts_are_counts_and_spikes_use_the_spread_within_records():
    import numpy as np

    from integrations.timenet.summary import _describe

    def entry(records):
        from integrations.timenet.summary import _robust_sd
        return {"display_name": "x", "dtype": "float32", "unit": "g", "periods": {60_000_000},
                "lengths": [len(r) for r in records], "present": len(records), "n": sum(map(len, records)),
                "missing": 0, "unit_range": 0, "within_second": [],
                "record_spread": [_robust_sd(r) for r in records]}

    carbs = [np.zeros(1440, dtype=np.float32) for _ in range(5)]
    for r in carbs:
        r[[480, 750, 1140]] = [42.5, 61.0, 33.3]
    out = _describe("meal_carbs", entry(carbs), np.concatenate(carbs), [60_000_000], 5)
    assert out["kind"] == "count" and out["suggestion"]["resample"] == "sum"

    # Two people at different levels: the spread across records is far larger than within one.
    rng = np.random.default_rng(0)
    glucose = [100 + 5 * rng.standard_normal(1440), 180 + 5 * rng.standard_normal(1440)]
    out = _describe("glucose", entry(glucose), np.concatenate(glucose), [60_000_000], 2)
    spike = out["suggestion"]["detectors"][1]
    assert 10 < spike["min_prominence"] < 20
    assert out["suggestion"]["prominence_across_records"] > 5 * spike["min_prominence"]


def test_preview_does_not_show_an_all_off_event_channel_as_a_miss():
    import numpy as np

    from integrations.timenet.preview import pick_examples
    from integrations.timenet.source import Window
    from timef.schema import Recording

    def window(row_id, glucose_present):
        values = np.zeros((2, 10), dtype=np.float32)
        if not glucose_present:
            values[0] = np.nan
        recording = Recording(row_id=row_id, user_id="", date="", values=values,
                              channel_names=("glucose", "meal"), display_names=("glucose", "meal"),
                              units=("mg/dL", ""), has_any_data=np.array([glucose_present, True]),
                              channel_variance=np.zeros(2, dtype=np.float32))
        return Window(record_id=0, start_us=0, period_us=60_000_000, recording=recording)

    windows = [window(f"meal-only-{i}", False) for i in range(6)] + [window("glucose", True)]

    def misses(channels):
        for seed in range(20):
            picked = pick_examples(windows, 2, np.random.default_rng(seed), channels)
            yield from (w.recording.row_id for w, why in picked if why == "data but no structural caption")

    assert set(misses(frozenset({"glucose"}))) == {"glucose"}
    assert any(m.startswith("meal-only") for m in misses(None))  # without channels, as before
