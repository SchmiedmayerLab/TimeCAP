---
name: caption-timenet-dataset
description: Run TimeCap on a dataset that is already in TimeNet (TimeF) format and give back a captioned TimeNet child dataset. Use when someone says "run TimeCap on my TimeNet dataset", "caption this TimeNet dataset", "add TimeCap captions to <registry path>", or wants to tune detectors and thresholds for their own signals. Walks the person through choosing signals, caption families, detectors and thresholds, previews the captions on example windows with plots, iterates on their feedback, then writes the final child dataset.
---

# Caption a TimeNet dataset with TimeCap

The person brings a TimeNet dataset. You help them build a **caption profile**
for it (which signals, which caption families, which detectors and thresholds,
on which time grid), check it with them on plotted example windows until they
are happy, and then write the captions as a TimeNet **child dataset**: it
holds only the captions and points at their dataset for the signals.

The person knows their data; you know TimeCap. Propose concrete settings with
a reason, show the effect, and let them decide. Never silently pick a
threshold they would care about.

Background, read when needed:

- `reference/caption-families.md`: every caption family, detector and
  parameter, resampling, time units and known pitfalls. Read it before
  proposing settings.
- `reference/profile-template.py`: the profile file you fill in.
- `reference/custom-extractors.md`: adding a new detector family or a
  cross-channel caption without touching TimeCap's code.
- `integrations/timenet/README.md`: the same workflow for people working
  without Claude, and how the child dataset works.

## Ground rules

- **Do not edit TimeCap's own code** (`extractors/`, `detectors/`,
  `templates/`, `synthesizers/`, the export scripts). Everything
  dataset-specific, including new detectors, lives in the person's profile
  file. This keeps existing caption runs and trained models unaffected.
- **Their data stays on their machine.** Do not upload signals, plots or
  captions anywhere. Plots contain their data: only show them locally. The
  child dataset copies the parent's license and access terms; before they
  share it, they should check that the parent's terms allow derived datasets.
- **Keep a decision log** (`decisions.md`, below) so the profile can be
  explained and reproduced later.
- Ask with the question tool when you have one (at most 4 questions per
  call, 2 to 4 options each, your recommendation first). Ask for numbers
  (thresholds, window lengths) in plain text, always with a proposed value
  and what it would change.

## Workspace

Work from the TimeCap repository root, in `timenet_profiles/<slug>/`
(git-ignored), where `<slug>` is a short name for their dataset:

```
timenet_profiles/<slug>/
  profile.py        # the caption profile (from reference/profile-template.py)
  summary.json      # output of the inspect step
  decisions.md      # what was decided and why, round by round
  review/round<N>/  # preview output of each round
```

## Workflow

Keep the person oriented: say which step you are in and what comes next.

### 1. Set up and inspect

1. Ask for the dataset's **version directory**
   (`<registry>/<org>/<name>/<version>`, the folder with `manifest.json`).
   The registry root defaults to three levels above it; ask if theirs differs.
2. Check that `timenet` is installed (`python -c "import timenet"`). If not,
   offer: `pip install -r integrations/timenet/requirements.txt`.
3. Run:
   ```bash
   python scripts/inspect_timenet.py <version_dir> --max_records 100 --json timenet_profiles/<slug>/summary.json
   ```
4. Show the summary as a short table: signal, kind
   (event / count / continuous / constant / waveform), period, unit, missing
   share, typical range. Point out anything that needs a decision: signals on
   different periods, missing units, signals present in only some records,
   kinds that look wrong (an hourly step *mean* is detected as continuous but
   is really a count). A period that says **irregular** means the records
   store only the timestamps that exist (for example minute rows with some
   rows missing). TimeCap puts those values on the caption grid by time and
   treats the gaps as missing, so tell the person and confirm the grid
   matches the usual spacing. Then go through the summary's warnings:
   - **Waveforms** (breathing or pulse waves, ECG, acceleration sampled
     faster than once a second): for short records (seconds to minutes) a
     fine grid such as `"10 milliseconds"` keeps the wave; ask which they
     want. On a grid of a second or coarser a plain mean averages the wave
     away. The usual choice there is the signal's amplitude per grid
     step, `ChannelSource(signal, "abs_mean")`, as TimeCap's WESAD pipeline does
     for respiration and BVP; it needs a wave centred on zero, and the
     summary's note says whether it is. Tell the person what the channel
     will describe (how strong the wave is, not its rate or shape), name it
     accordingly (for example "breathing amplitude"), and let them choose
     it or leave the signal out. See "Fast signals" in
     `reference/caption-families.md`.
   - **Probably rescaled values** (no unit, all values between 0 and 1) or
     **rescaled per record** (every record spans exactly 0 to 1): values have
     no physical meaning, statistical captions will report scaled numbers,
     and a fixed threshold can mean different things in different records.
     Ask whether they have the original units; if not, say which captions
     this weakens and judge thresholds on the preview plots rather than on
     the numbers.
5. If the signal names match a built-in profile (`mhc-daily`, `mhc-weekly`,
   `wesad`; see `integrations/timenet/profiles.py`), say so and offer it as a
   starting point.

### 2. Decide what to caption (question rounds)

Go through these in order, a few questions at a time. Record each answer in
`decisions.md`.

1. **Purpose.** What will the captions be used for (training a model,
   search, describing the data), so that you can judge what matters.
2. **Signals.** Which signals to caption, their display names ("heart
   rate", not `hk_watch:HKQuantity...`) and units. Values must already be in
   the stated unit; unit conversion belongs in the connector that built their
   dataset, not in TimeCap.
3. **Kind of each signal.** Confirm event / count / continuous. This
   decides the families and the resample method. Waveforms: see step 1.
4. **Caption families per signal** (see `reference/caption-families.md`):
   - statistical (mean, range, spread over the window),
   - structural: trends and spikes, from detectors,
   - semantic: intervals of an event signal ("walking from 30 to 45"),
   - cross-channel: captions about several signals together. The existing
     ones only fit MHC or WESAD channels; new ones need a synthesizer
     (`reference/custom-extractors.md`).
   Ask whether they want the **existing detectors** (trend, spike), and
   whether they want **new ones** (for example sustained high or low levels,
   level shifts, threshold crossings). New ones go in the profile file.
5. **Time grid and windows.** What one caption window should be (a day, an
   hour, a session or the whole record) and at what resolution to caption:
   one grid for all signals: milliseconds, seconds, minutes, hours or days,
   optionally with a step (`"10 milliseconds"`, `"15 minutes"`); start from
   the summary's **suggested grid**. Any sampling rate works, also rates that
   do not divide the grid (256 Hz on 10 ms). Finer signals are
   aggregated to the grid: confirm the method per signal (`sum` for counts,
   `mean` or `max` for continuous signals, `max` for events). One level is
   enough for records about as long as one window. For records of weeks to
   years, offer **one level per scale**, as the `generic` profile does on its
   own: day windows on a minute grid, 30-day windows on an hour grid,
   365-day windows on a day grid, each with its own `name`. Windows start at
   the record's first sample.
6. **Starting thresholds.** Propose the suggestions from `summary.json`
   in plain words: a spike prominence of about three robust standard
   deviations within a record (`prominence_across_records`, the same over
   all records, is the better start when records are short and flat), and a
   spike height at the 99th percentile of non-zero counts. Say them
   concretely ("a heart rate spike must rise at least 9 bpm above its
   surroundings"), and ask if
   they have domain thresholds instead (for example "anything above 100 bpm
   at rest counts").

### 3. Write the profile

Copy `reference/profile-template.py` to `timenet_profiles/<slug>/profile.py`
and fill it in from the decisions, with one `Level`. Use
`templates_for(time_unit)` so captions name the right unit. Check that it
loads:

```bash
python -c "import sys; sys.path.insert(0, '.'); from integrations.timenet.profiles import load_profile; print(load_profile('timenet_profiles/<slug>/profile.py:PROFILE'))"
```

### 4. Preview and iterate

Each round:

1. Run the preview (it writes nothing to the registry):
   ```bash
   python scripts/preview_timenet_captions.py <version_dir> \
       --profile timenet_profiles/<slug>/profile.py:PROFILE \
       --out timenet_profiles/<slug>/review/round<N> --examples 8 --stats_records 100 --seed <N>
   ```
2. Read `stats.md` (how many windows get each caption type per channel) and
   **look at every example plot yourself** before showing it. Each plot
   shows the signals, every caption numbered with its window shaded (orange
   structural, green semantic, purple cross-channel) and every spike a
   detector found as a red triangle. `examples.md` lists the numbered
   captions.
3. Show the person the plots and the stats (send the images if you can,
   otherwise give the paths). Say what you see first, honestly: real events
   that were missed, detections that look like noise, captions that are
   wrong or hard to read. Then ask, per example, whether it matches what
   they would say about that window, and collect feedback by caption number
   ("3 is noise", "the walk at 12 is missing").
4. Turn the feedback into one or two concrete changes, explain each in
   plain words and in parameters ("raise the spike prominence from 9 to 15
   bpm, so small wiggles no longer count"), and apply them after they agree.
   Log each round in `decisions.md`: what was seen, what changed, why.
5. Rerun. Use the same `--seed` to compare a change on the same examples,
   and a new seed every round or two so the profile is not tuned to a
   handful of windows. Look at the stats as well as the examples: a share of
   100% for spikes usually means the threshold is too low, 0% that it is too
   high or the detector does not fit. More than about two trends per channel
   and window usually means the trend settings are too loose for the window
   length (see "Trends on short windows" in `reference/caption-families.md`).

Go through many examples, not just the first good-looking ones. Before
finishing, ask explicitly whether they are happy with every captioned signal,
then do a last preview on a fresh seed and more records
(`--stats_records 300`) as a check.

### 5. Write the captioned dataset

Ask for the child's ID (default `<parent id>-timecap`) and version (default
`0.1.0`), then run:

```bash
python scripts/caption_timenet.py <version_dir> \
    --profile timenet_profiles/<slug>/profile.py:PROFILE \
    --dataset_id <org>/<name>-timecap --dataset_version 0.1.0
```

For a large dataset, try `--max_records 50` first and time it. Then check
the result:

- the script's caption counts and the skipped samples (a large
  `partial_window_samples` means records do not divide into whole windows);
- the child directory holds only `manifest.json` and `control.duckdb`;
- the captions read back:
  ```bash
  python -c "import sys; sys.path.insert(0, '.'); from pathlib import Path; from integrations.timenet.child import read_captions; c = read_captions(Path('<child_dir>'), sources_root=Path('<registry>')); print(len(c), 'windows,', sum(map(len, c.values())), 'captions')"
  ```

### 6. Hand back

Tell them:

- where the child dataset is, and that it needs the parent in the same
  registry to be opened (it stores no signal values);
- how captions are stored: one TimeNet annotation per caption, with the
  caption type, the TimeCap `row_id` of its window and its window
  in the record's time (see `integrations/timenet/captions.py`);
- where the profile and `decisions.md` are, so they can rerun or adjust it.

Offer to keep the profile in the repository (outside `timenet_profiles/`) if
they want to share it; ask first.
