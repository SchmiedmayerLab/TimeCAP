<!--

This source file is part of the TimeCAP open-source project

SPDX-FileCopyrightText: 2026 Schmiedmayer Lab and the project authors (see CONTRIBUTORS.md)

SPDX-License-Identifier: MIT

-->

# TimeCAP

[![Build and Test](https://github.com/SchmiedmayerLab/TimeCAP/actions/workflows/static-analysis.yml/badge.svg)](https://github.com/SchmiedmayerLab/TimeCAP/actions/workflows/static-analysis.yml)
[![REUSE status](https://api.reuse.software/badge/github.com/SchmiedmayerLab/TimeCAP)](https://github.com/SchmiedmayerLab/TimeCAP/actions/workflows/repository-standards.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)

Dataset-agnostic pipeline that turns raw multi-channel sensor recordings into
language-model-ready captions. The current reference implementation targets the
MyHeartCounts (MHC) wearable dataset at daily and weekly resolution.

## Pipeline overview

The pipeline reads rows from a HuggingFace dataset, and a `Transformer` maps each row to the internal `Recording` schema.
An `Annotator` then runs four caption extractors over each recording:
the `StatisticalExtractor` (per-channel summary statistics),
the `StructuralExtractor` (trends and spikes),
the `SemanticExtractor` (activity windows),
and the `CrossChannelExtractor` (workout and sleep events across channels).
The output is a `CaptionResult` that holds the recording and its annotations.

- **`Transformer`** maps a source-dataset row to the internal `Recording` schema
  (per-channel float arrays + metadata).
- **`Annotator`** runs a list of `CaptionExtractor`s and returns one
  `Annotation` per (channel, time-window, caption-type) it observes.
- **Caption phrasing** is template-driven (`templates/templates.json`,
  `templates/templates_hourly.json`); each annotation deterministically picks a
  template variant from a row-derived seed.

Adding a new source dataset means writing one `Dataset`, one `Transformer`, and
a `ChannelConfig` describing channel names, units, and aggregators — no changes
to the core pipeline.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Point the loader at a HuggingFace MHC export:

```bash
export MHC_DATASET_DIR=<path-to-daily-hf-dataset>     # for daily
export MHC_WEEKLY_DATASET_DIR=<path-to-weekly-hf>     # for weekly
```

## Generating captions

Single-process export:

```bash
python scripts/export_captions.py \
    --variant weekly \
    --out exports/lean_full
```

Common flags:

| Flag | Default | Notes |
|------|---------|-------|
| `--variant {daily,weekly}` | `weekly` | Which MHC resolution to caption. |
| `--out <dir>` | `exports/lean_full` | Output directory for Arrow shards. |
| `--max_rows <n>` | unset | Cap row count for a smoke test. |
| `--start <i>` / `--end <j>` | full range | Slice for parallel/sharded runs. |
| `--min_wear_pct <p>` | `0.0` | (daily) drop low-wear days. |
| `--min_valid_hours <h>` | `0` | (weekly) drop weeks with too few valid hours. |
| `--min_active_channels <k>` | `0` | Drop rows with fewer active channels. |
| `--split_file <json>` | unset | Use canonical sharable-user splits. |
| `--allow_failures` | off | Skip rows that fail instead of stopping; each is logged to `<out>/failed_rows.jsonl`. |

Each shard writes an Arrow file under `<out>/recordings_*.arrow` containing the
`Recording` data plus all `Annotation`s.

### Parallel sharded export

For large jobs the helper script splits the dataset into `N` Slurm jobs:

```bash
export MHC_WEEKLY_DATASET_DIR=<path>
./scripts/export_captions_sharded.sh weekly 4 exports/lean_full
```

A row that fails stops its shard. Set `ALLOW_FAILURES=1` to skip and log failed rows instead.

### Running TimeCap on a TimeNet dataset

TimeCAP runs on its own. It can also caption any dataset in
[TimeNet](https://pypi.org/project/timenet/)'s TimeF format and write the
captions back as a TimeNet child dataset. The child stores only the captions
and points at the original dataset for the signals, so it never copies the
data, and it keeps the original dataset's access terms.

```bash
pip install -r integrations/timenet/requirements.txt
python scripts/caption_timenet.py <registry>/<org>/<name>/<version> --profile generic
```

`--profile` picks the channels and extractors: `mhc-daily`, `mhc-weekly` and
`wesad` give the same captions as the export scripts, and `generic` gives
statistical, trend and spike captions on any dataset at any sampling rate.
`generic` captions each record whole, and records of several days or more
also per day, per 30 days and per 365 days, so a year of data gets captions
at every scale. Reading the child needs the
original dataset in the same registry. The code is in `integrations/timenet/`.

A profile can caption on several levels, each with its own channels, time grid,
extractors and window length. Signals sampled more finely than a level's grid
are aggregated to it (`mean`, `sum`, `min` or `max` per channel), and a level
can derive several channels from one signal. For example,
`integrations/timenet/examples/heart_rate_steps.py` finds heart rate spikes per
second in one-hour windows, and step spikes per hour in one-day windows next
to the hourly mean and maximum heart rate:

```bash
python scripts/caption_timenet.py <version_dir> \
    --profile integrations/timenet/examples/heart_rate_steps.py:PROFILE
```

Captions of all levels go into one child dataset. Each caption's `row_id` and
its `timecap_level` metadata name its level. Copy the example to write a
profile for your own signals.

To choose signals, detectors and thresholds for your own dataset and check
them on plotted examples, see `integrations/timenet/README.md`. In Claude
Code, ask it to run TimeCap on your TimeNet dataset: the
`caption-timenet-dataset` skill walks you through it.

## Library usage

```python
from annotator import Annotator
from captionizer import Captionizer
from extractors.semantic import SemanticExtractor
from extractors.structural import StructuralExtractor
from mhc.constants import MHC_CHANNEL_CONFIG
from mhc.cross_channel import default_extractor
from mhc.dataset import MHCDataset
from mhc.transformer import MHCTransformer

dataset = MHCDataset()
annotator = Annotator([
    StructuralExtractor(MHC_CHANNEL_CONFIG),
    SemanticExtractor(MHC_CHANNEL_CONFIG),
    default_extractor(MHC_CHANNEL_CONFIG),
])
captionizer = Captionizer(dataset, MHCTransformer(), annotator)
result, _ = captionizer.run(max_rows=10)
```

## Inspecting the output

The interactive explorer steps through one row at a time, switches signals, and
overlays detector events on the time series:

```bash
python explorer.py --min-wear-pct=50.0
```

## WESAD

WESAD support adds a second dataset path for the same captioning pipeline. It
lets you work with the raw WESAD sensor recordings, preprocess them into the
stored `timef` format on demand, and then inspect or export them with the same
annotator/explorer flow used for MHC.

Typical workflow:

```bash
python3 explorer.py --wesad
python3 scripts/export_wesad_captions.py --out exports/wesad_poc
```

If you already have a stored dataset, you can still point the tools at it with
`--wesad-dataset-dir /path/to/wesad_timef`. If not, the WESAD dataset adapter
will fall back to raw subject folders under `data/WESAD` and the transformer
will run the preprocessing steps inline.

The WESAD mode includes:

- a dedicated `wesad/` dataset adapter and transformer
- WESAD-specific templates and synthesizers for stress, recovery, and amusement
- support for either a prebuilt stored dataset or raw WESAD folders
- the same downstream explorer/export pipeline used for the other datasets

## Datasets

The caption datasets produced with this pipeline, MHCap and WESADCap, are described in [DATASET.md](DATASET.md).

## Layout

```
captionizer.py        Orchestration (Dataset + Transformer + Annotator)
annotator.py          Runs a list of extractors over one Recording
extractors/           Caption extractors (statistical / structural / semantic / cross-channel)
detectors/            Trend and spike detectors used by structural extractor
synthesizers/         Cross-channel caption synthesizers (workout, sleep, …)
templates/            Caption phrasing templates
mhc/                  MHC daily dataset adapter
mhc_weekly/           MHC weekly dataset adapter
timef/                Internal Recording / CaptionResult schema
exporters/            Arrow shard writer and the shared export run
integrations/timenet/ Optional: caption TimeNet datasets
scripts/              CLI entry points (caption export, training, eval)
tests/                Output snapshot tests
```

## Testing

The tests lock the pipeline's current output so refactors can't silently change results. They run the export scripts end to end on small synthetic datasets and compare every caption, window, label and signal value with snapshots in `tests/snapshots/`. They also check the stored Arrow format and the training samples built from it.

```bash
pip install -r requirements.txt -c tests/requirements-lock.txt pytest
python -m pytest
```

`tests/requirements-lock.txt` pins the package versions the snapshots were generated with (Python 3.12).

To check the restricted real datasets as well, run `python -m pytest -m real_data`. This stores only one hash per exported row, outside the repository (`TIMECAP_REAL_SNAPSHOT_DIR`, default `~/TimeCap/results/output-snapshots`). See `tests/test_real_data_regression.py` for the options.

A failing snapshot test means the output changed. If the change is intended, regenerate the snapshots with `TIMECAP_UPDATE_SNAPSHOTS=1 python -m pytest` and explain the change in the pull request.

## Contributing

Contributions to this project are welcome. Please make sure to read the [contribution guidelines](https://github.com/SchmiedmayerLab/.github/blob/main/CONTRIBUTING.md) and the [contributor covenant code of conduct](https://github.com/SchmiedmayerLab/.github/blob/main/CODE_OF_CONDUCT.md) first. You can find a list of contributors in the [CONTRIBUTORS.md](CONTRIBUTORS.md) file.

## License

This project is licensed under the MIT License. See [LICENSE.md](LICENSE.md) for more information.

## Citation

If you use this software, please cite it using the metadata in [CITATION.cff](CITATION.cff), which GitHub surfaces through the [*Cite this repository*](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files) button.

## Our Research

For more information, visit the [Schmiedmayer Lab GitHub organization](https://github.com/SchmiedmayerLab).

![Schmiedmayer Lab](https://raw.githubusercontent.com/SchmiedmayerLab/.github/main/assets/footer-light.png#gh-light-mode-only)
![Schmiedmayer Lab](https://raw.githubusercontent.com/SchmiedmayerLab/.github/main/assets/footer-dark.png#gh-dark-mode-only)
