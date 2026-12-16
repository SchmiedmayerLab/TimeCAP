<!--

This source file is part of the TimeCAP open-source project

SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)

SPDX-License-Identifier: MIT

-->

# Roadmap

Work that is planned but not part of the current release.

## TimeCap 2.0

### Waveform signals

TimeCap captions on a grid of one second or coarser, so signals sampled
faster than once a second whose shape matters are not supported: breathing
and pulse (PPG) waves, ECG, EEG, acceleration. A one-second mean erases a
pulse wave and blurs a breathing wave. `scripts/inspect_timenet.py` marks
such signals as `waveform` and the caption-timenet-dataset skill leaves them
out.

Planned:

- Channels derived from a waveform, computed at the waveform's own rate and
  put on the caption grid: breathing rate and depth from a breathing wave,
  pulse rate from a pulse wave, and similar.
- Detectors for derived channels, for example breathing pauses (breathing
  depth stays low).
- A first version was tried on HAReSPOD from the HEARTS benchmark
  (2026-12-16): a `ChannelSource` method that takes a function, and a
  profile with breathing rate, breathing depth, pulse rate and breathing
  pauses. It worked, but fixed thresholds misread shallow breathing in
  rescaled segments, so thresholds should be relative to each record. The
  patch and profile are kept outside the repository, in the workspace's
  `archive/2026-12-16-timecap2-*` files.

### Captioning on several levels

Different grids and windows for different signals in one profile: for
example heart rate spikes per second in one-hour windows, and step spikes
per hour in one-day windows, with captions of every level in one TimeNet
child dataset. Built on the branch `karl/timenet-multilevel` (levels,
resampling finer signals to a level's grid, a level tag on each caption)
but not part of the current release. Until then, a profile uses one level.

### Caption wording

Some templates read "A increasing trend". The templates stay as they are in
the current release so that captions match the ones the paper's models were
trained on; fix the article (and check the other templates) in 2.0.
