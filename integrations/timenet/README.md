<!--

This source file is part of the TimeCAP open-source project

SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)

SPDX-License-Identifier: MIT

-->

# Captioning a TimeNet dataset

If your dataset is already in [TimeNet](https://pypi.org/project/timenet/)'s
TimeF format, TimeCap can caption it and give the captions back as a TimeNet
**child dataset**. The child holds only the captions. It points at your
dataset for the signals, so no data is copied, and it keeps your dataset's
license and access terms. Opening the child needs your dataset in the same
registry.

```
your dataset (parent)                     captions (child)
<registry>/<org>/<name>/<version>   <--   <registry>/<org>/<name>-timecap/0.1.0
  signals                                   manifest.json, control.duckdb
                                            one annotation per caption
```

## With Claude Code

Open Claude Code in the TimeCap repository and say, for example:

> Run TimeCap on my TimeNet dataset at /data/registry/myorg/sleepstudy/1.0.0

The `caption-timenet-dataset` skill (`.claude/skills/`) then guides you
through the steps below. It asks which signals to caption, which caption
families, detectors and thresholds to use, and at what time resolution. It
shows you plotted example windows of what the detectors find and changes the
settings with you until you are happy. Then it writes the child dataset.
Your choices are saved in a profile file and a decision log under
`timenet_profiles/<name>/` (not committed).

## By hand

Install the optional dependency once:

```bash
pip install -r integrations/timenet/requirements.txt
```

### 1. Look at your signals

```bash
python scripts/inspect_timenet.py <registry>/<org>/<name>/<version>
```

This lists each signal with its kind (`event`, `count`, `continuous` or
`constant`), sampling period, unit, missing share and value range, and
suggests caption families and starting thresholds from the values.

### 2. Write a profile

A profile says what to caption and how. Copy
`.claude/skills/caption-timenet-dataset/reference/profile-template.py` to a
file of your own and fill it in. A profile has:

- **channels**: which signals, their display names and units;
- **caption families**: statistical summaries, structural captions from
  trend and spike detectors, semantic captions for on/off event signals, and
  cross-channel captions;
- **detector settings**, for example how far a spike must rise above its
  surroundings (`min_prominence`);
- **a time grid and a window length**, for example one sample per minute in
  one-day windows. Grids count in milliseconds, seconds, minutes, hours or
  days, optionally with a step (`"10 milliseconds"`, `"15 minutes"`), so any
  sampling rate works: from 48 kHz vibration to daily values. Signals sampled
  more finely are aggregated to the grid, also when the rate does not divide
  it (256 Hz on 10 ms), with a method you choose per signal (`sum` for
  counts, `mean` for heart rate, `abs_mean` for the amplitude of a wave,
  `std` for bursts of activity). `inspect_timenet.py` suggests a grid.

Different resolutions for different signals in one profile (several
levels, see `integrations/timenet/examples/heart_rate_steps.py`) are planned
for TimeCap 2.0 (`ROADMAP.md`); for now, use one level. Signals sampled
faster than once a second whose shape matters (breathing or pulse waves,
ECG) are marked `waveform` by `inspect_timenet.py`. Caption them on a grid
fine enough to keep the wave (10 ms for ECG), or by their amplitude
(`abs_mean`, as in TimeCap's WESAD pipeline) or spread (`std`) on a coarser
grid. Every setting
is explained in
`.claude/skills/caption-timenet-dataset/reference/caption-families.md`, and
`reference/custom-extractors.md` there shows how to add your own detectors
without changing TimeCap.

The built-in profiles are `mhc-daily`, `mhc-weekly` and `wesad` (for
datasets with those channel names) and `generic` (statistical, trend and
spike captions on every signal of any dataset, on a grid it picks; a signal
much faster than that grid also gets a channel for its spread). `generic`
captions each record whole and adds levels for long records: per day on a
minute grid once a record lasts two days, per 30 days on an hour grid once it
lasts two months, and per 365 days on a day grid once it lasts two years. A
signal slower than such a grid moves the level to a coarser one, and a level
whose windows would hold fewer than 24 samples is left out. Windows start at
the record's first sample, not at midnight or the first of a month. Each
caption's `row_id` and `timecap_level` name its level (`day`, `month`,
`year`, `record`); `--level` in the preview shows one of them, and
`--window_samples` turns the extra levels off.

### 3. Preview and tune

```bash
python scripts/preview_timenet_captions.py <version_dir> --profile my_profile.py:PROFILE --out review/round1
```

This captions a sample of records without writing anything back. In
`review/round1/`:

- `stats.md`: per channel and caption type, the share of windows with a
  caption. A spike share near 100% usually means noise counts as spikes.
- `example_<n>.png`: example windows with every caption numbered, its window
  shaded, and every detected spike marked with a red triangle. Examples
  include windows with the most detections and windows with data but none.
- `examples.md`: the numbered captions of each example.

Change the settings and preview again until the captions say what you would
say about those windows. Use `--seed` to see other records.

### 4. Caption the whole dataset

```bash
python scripts/caption_timenet.py <version_dir> --profile my_profile.py:PROFILE \
    --dataset_id <org>/<name>-timecap --dataset_version 0.1.0
```

The child is written next to your dataset in the registry. Read the
captions back with `integrations.timenet.child.read_captions`, or with
TimeNet's own reader as annotations.

## How captions are stored

Each caption is one TimeNet annotation on the signal it describes (see
`captions.py`):

- the value is the caption text; the content metadata holds the
  `caption_type` and, for some captions, a `label`;
- the span is the caption's window in the record's time, in microseconds (a
  point for a single spike, nothing for whole-window captions);
- the occurrence metadata holds what is needed to rebuild the caption:
  `timecap_row_id` (the window), `caption_index`, `channel_idxs`, the
  window's start and sampling period, and `timecap_level` for profiles with
  several levels.

## Code

| File | What it does |
|---|---|
| `source.py` | Reads records as TimeCap recordings: windows, resampling to the grid |
| `profiles.py` | Profiles and levels, the built-in profiles, `load_profile` |
| `captions.py` | Converts captions to TimeNet annotations and back |
| `child.py` | Writes and reads the captions-only child dataset |
| `summary.py` | Signal summary behind `scripts/inspect_timenet.py` |
| `preview.py` | Sample captions, statistics and plots behind `scripts/preview_timenet_captions.py` |
| `examples/` | Example profiles to copy |
