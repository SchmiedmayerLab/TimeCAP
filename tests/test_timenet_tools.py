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
