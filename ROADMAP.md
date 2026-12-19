<!--

This source file is part of the TimeCAP open-source project

SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)

SPDX-License-Identifier: MIT

-->

# Roadmap

Work that is planned but not part of the current release.

## TimeCap 2.0

### Waveform signals

TimeCap's TimeNet integration captions any sampling rate, on grids down to a
millisecond. A fast wave (breathing and pulse (PPG) waves, ECG, EEG,
acceleration) can be captioned on a fine grid, where spikes and trends
describe the wave itself, or on a coarser grid by its amplitude (`abs_mean`,
as in the WESAD pipeline) or spread (`std`), which describes how strong the
wave is but not its rate or shape.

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

Profiles can caption on several levels, and the `generic` profile adds day,
30-day and 365-day levels to long records on its own. Still open:

- Calendar windows. Windows start at a record's first sample, so a "day"
  runs from 14:00 to 14:00 when the record starts at 14:00, and a "month" is
  30 days. Midnight and calendar months need the record's start time and
  time zone.
- Sustained changes. A week of raised heart rate on the month or year level
  is a plateau, not a spike or a trend, so no caption names it. A
  level-shift detector would.

### Caption wording

Some templates read "A increasing trend". The templates stay as they are in
the current release so that captions match the ones the paper's models were
trained on; fix the article (and check the other templates) in 2.0.
