# Caption families, detectors and settings

What TimeCap can say about a window, which settings control it, and how to
tune them. Positions and lengths are in **samples of the level's grid**
(one sample per grid step, such as a minute or 10 ms), not in seconds.
Captions still name positions in the grid's unit: on a grid of
`"10 milliseconds"`, grid sample 435 is "millisecond 4350".

**Gaps change what lengths mean.** Missing samples are dropped before
detection, so `SpikeDetector`'s `min_distance` and `min_width` and
`TrendDetector`'s `min_window` count the remaining *readings*. On a signal
with gaps (CGM every 5 minutes on a one-minute grid, heart rate only while
the watch is worn) they cover more time than their value: `min_distance=10`
on 5-minute CGM is 50 minutes. `TrendDetector`'s `min_span` and every
reported position are in grid steps. Check the summary's missing share and
set these from the reading interval.

## The pieces of a profile

- **`ChannelConfig`** (`extractors/__init__.py`): the channels of one level
  and how to caption them.
  - `names`: channel names, in order.
  - `meta`: `name -> (display name, unit, decimals)`. Needed for every
    continuous channel (statistical captions read it).
  - `continuous`: the channels with numeric values (statistical captions).
    Leave event channels out.
  - `detectors`: `name -> [TrendDetector(...), SpikeDetector(...)]`.
  - `groups`: `{"activity": {...}, "sleep": {...}}`, the event channels
    that get semantic captions.
  - `aggregators`: `name -> NonZeroAggregator()` to ignore zeros in
    statistical captions (when 0 means "not worn", not a real value).
  - `time_unit`: the level's grid: `"milliseconds"`, `"seconds"`,
    `"minutes"`, `"hours"` or `"days"`, optionally with a whole step
    (`"10 milliseconds"`, `"15 minutes"`). With a step, only TimeCap's own
    `StatisticalExtractor` and `StructuralExtractor` can be used, because
    they are the ones that convert positions to the unit.
  - `templates_path`: always `templates_for(time_unit)`, so captions say
    "hours" on an hourly grid. Other templates say "minutes".
- **`Level`** (`integrations/timenet/profiles.py`): one pass over the
  records with a config, an annotator, `window_samples` (`None` captions each
  record whole), a `name` (required when there are several levels) and
  `sources`.
- **`ChannelSource(signal, method)`** (`integrations/timenet/source.py`):
  where a channel comes from when it is not simply the signal of the same
  name, and how to aggregate it to the grid: `mean`, `sum`, `min`, `max`.
  Missing samples are ignored; a bin with no sample stays missing. Booleans
  default to `max`; other signals must name a method when they are
  resampled. Several channels may come from one signal (hourly mean and max
  heart rate).
- **`Annotator([...extractors])`**: the caption families to run, in order.

Record requirements: signals on a regular time axis whose period divides
the grid's period, all starting at the same time in a record. Records are cut
into windows of `window_samples`; leftover samples at the end are skipped and
counted.

## Statistical (`StatisticalExtractor`)

One caption per continuous channel with data: mean, spread, min and max over
the window ("heart rate averaged 65 bpm, ranging from 55 to 123"). Settings:
`meta` (display name, unit, decimals) and `aggregators`. Almost always worth
keeping.

## Structural (`StructuralExtractor` + detectors)

Captions from the detectors of each channel, strongest first.

### `TrendDetector` (`detectors/trend.py`)

Fits straight lines over sliding windows of several sizes and keeps
segments that clearly rise or fall. One caption per trend segment
("heart rate was increasing from minute 300 to 420").

| setting | default | meaning | turn it |
|---|---|---|---|
| `window_fracs` | `(0.1, 0.25, 1.0)` | sliding window sizes as fractions of the window | add smaller fractions to find shorter trends |
| `window_sizes` | `None` | sliding window sizes in samples, added to the fractions | set when trends have a known length |
| `min_window` | 12 | smallest sliding window in samples (at least 3) | lower for short windows (a 24-hour day needs 3 to 6) |
| `max_window` | `None` | largest sliding window | cap to avoid whole-window trends |
| `stride_frac` | 0.25 | step between sliding windows, as a fraction of their size | lower for finer starts, slower |
| `min_coverage` | 0.75 | share of samples that must be present | lower for gappy signals |
| `min_effect` | 1.25 | change over the segment divided by the signal's spread | **raise to drop weak trends**, lower to find more |
| `min_r2` | 0.5 | how well a straight line fits (0 to 1) | raise for cleaner, more linear trends |
| `min_span` | 10 | shortest trend kept, in samples | raise to drop short trends |
| `merge_gap` | 5 | segments closer than this are merged | raise to join broken trends |
| `filter_zeros` | False | ignore zero samples | True when 0 means "no data" |

**Trends on short windows.** The defaults suit long windows (a day of
minutes). On short windows (a few hundred samples) and on stepped signals
(a heart rate that changes in jumps), they report many short trends back to
back: every small slope over 12 samples counts. Start with `min_span` at
about 10% of the window (30 for a 300-sample window), `min_window` similar,
and `min_effect` around 2.0, then check that the preview shows about one or
two trends per channel and window, each a change a person would call a
trend.

### `SpikeDetector` (`detectors/spike.py`)

Finds peaks (SciPy's `find_peaks` steps: height, distance, prominence,
width), scores them by `prominence + 0.25 * width` and keeps the best. One
caption per channel and window, listing the spike positions ("heart rate
peaked at seconds 649, 2245 and 3041"); its window runs from the first to the
last spike.

| setting | default | meaning | turn it |
|---|---|---|---|
| `min_height` | `None` | absolute value a peak must reach | set for domain thresholds ("above 100 bpm", "more than 500 steps an hour") |
| `min_prominence` | 0.0 | how far a peak rises above its surroundings, in the signal's unit | **the main noise control**: raise until noise peaks disappear |
| `min_distance` | 1 | samples between kept peaks; of close peaks the higher stays (the earlier on ties) | raise so one event is not reported as several |
| `min_width` | 1 | peak width at half prominence, in samples (at least 1) | raise to drop one-sample glitches |
| `top_k` | `None` | at most this many spikes per caption | 3 or 4 keeps captions readable |
| `filter_zeros` | False | ignore zero samples | True for counts where 0 means "nothing happened" and only active periods should compete |

`max_cluster_peaks` and `soft_top_k_margin` are accepted but currently not
used.

**Pitfall: rescaled values.** When values were rescaled to 0-1 (the summary
warns), `min_height` and `min_prominence` are in scaled units, and the same
number can mean a large change in one record and a small one in another.
Choose them on the preview plots, and prefer `min_prominence` (a rise
relative to the surroundings) over `min_height`.

**Pitfall: single-sample spikes on a coarse grid.** On an hourly grid, a
burst inside one hour is a peak one sample wide, and its width at half
prominence is very close to 1 (0.999 or 1.003 depending on the neighbours).
`min_width=1` then drops some of them at random. If single-sample spikes go
missing, allow narrower peaks in the profile file:

```python
from detectors.spike import SpikeDetector


class NarrowSpikeDetector(SpikeDetector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.min_width = 0.5  # keep peaks one sample wide
```

**Pitfall: noise looks like spikes.** With a low `min_prominence` the
detector always finds `top_k` "spikes", even in pure noise, and the stats
show spikes in 100% of windows. Raise `min_prominence` (or set `min_height`)
until quiet windows get no spike caption.

## Semantic (`SemanticExtractor`)

For event channels (on/off, or non-zero while something is happening): one
caption per run of consecutive non-zero samples ("walking from minute 30 to
45"). The channel must be in `groups["activity"]` (the caption gets the
channel as its label) or `groups["sleep"]`. Setting: `min_minutes` (shortest
run kept, in samples despite the name), passed as
`SemanticExtractor(config, min_minutes=5)`. The caption is attached to the
event channel and all continuous channels.

## Cross-channel (`CrossChannelExtractor` + synthesizers)

Captions about several channels together ("heart rate rose during the
walk"). The existing synthesizers (`synthesizers/`, `mhc/cross_channel.py`,
`synthesizers/wesad_states.py`) look for MHC or WESAD channel names, so they
only fit datasets with those channels. For other datasets, write a
synthesizer in the profile file (`custom-extractors.md`). A simpler option
that needs no code: aggregate the signals to a common grid (for example
hourly steps with `sum` next to hourly heart rate with `mean`) and caption
each.

## Fast signals (waveforms)

Signals sampled faster than once a second whose shape matters (breathing
and pulse waves, ECG, EEG, acceleration) are marked `waveform` by the
summary. There are two ways to caption them:

- **On a fine grid** (for example `"10 milliseconds"` for 250 Hz ECG, in
  windows of a few seconds): spikes and trends then describe the wave itself.
  The summary's suggested grid does this for short records.
- **On a coarser grid** (a second or more): a plain mean per grid step
  averages a wave around its baseline away. Caption the wave's amplitude
  instead, as TimeCap's WESAD pipeline does for respiration and BVP, or its
  spread, which also works for a wave that is not centred on zero:

```python
ChannelSource("respiration", "abs_mean")   # mean absolute value per grid step
ChannelSource("eog", "std")                # spread within each grid step (bursts of eye movement)
```

- This works for a wave centred on zero (the summary's note says whether it
  is). For a wave that is not, `abs_mean` equals the mean, which keeps only
  slow changes of the wave's level; say so, or leave the signal out.
- The channel describes how strong the wave is: statistical captions give
  its typical amplitude, trends a growing or shrinking amplitude, spikes a
  short burst (a deep breath, movement). It does not describe the rate or
  shape, so name it for what it is ("breathing amplitude", not
  "breathing").
- Amplitudes are often in arbitrary units; judge spike and trend
  thresholds on the plots.

## Choosing grids and windows

- Pick the window first: the span one caption set should describe (a
  session, an hour, a day, a week). Captions name positions inside it, so
  very long windows give big numbers ("second 61234").
- Pick the grid so the events of interest are a few samples wide or more:
  heart rate spikes need seconds, walks need minutes, daily rhythm needs
  hours. A profile uses one grid for all its signals; different grids for
  different signals (several levels) are planned for TimeCap 2.0.

## What the statistics tell you

`stats.md` from the preview gives, per channel and caption type, the share
of windows (with data) that got a caption and the mean count per window.

- Spikes in about 100% of windows: threshold too low (noise counts).
- 0% spikes or trends: threshold too high, wrong grid, or the detector does
  not suit the signal.
- Many semantic captions per window: `min_minutes` too low, or the event
  signal flickers (consider a coarser grid with `max`).
- A channel with few windows with data: check `present_in` and
  `missing_fraction` in the summary before tuning it.
