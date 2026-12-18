# New detectors and caption families, in the profile file

Everything here goes into the person's `profile.py`, never into TimeCap's
own modules, so existing caption runs do not change. Show the person the
captions a new piece produces in the preview loop like any other setting.

Caption types are fixed: `statistical`, `structural`, `semantic`,
`cross_channel` (`extractors.VALID_CAPTION_TYPES`). A new detector family
produces `structural` captions; a caption about several channels is
`cross_channel`.

## A new detector family: extend the structural extractor

The built-in `StructuralExtractor` only knows the phrasings of trends and
spikes (`templates/*.json`). A new kind of event (a sustained high level, a
level shift, a threshold crossing) needs its own wording. An `Annotator`
takes one extractor per caption type, so subclass `StructuralExtractor`:
keep its trend and spike captions and add the new ones. Example: sustained
high values.

```python
import numpy as np

from extractors import ChannelConfig
from extractors.structural import StructuralExtractor
from timef.schema import Annotation, Recording
from util import capitalize

UNIT_WORD = {"milliseconds": "millisecond", "seconds": "second", "minutes": "minute", "hours": "hour", "days": "day"}


class StructuralWithSustainedHigh(StructuralExtractor):
    """Trend and spike captions, plus periods where a channel stays above a threshold."""

    def __init__(self, config: ChannelConfig, thresholds: dict[str, float], min_samples: int):
        super().__init__(config)
        self.thresholds = thresholds
        self.min_samples = min_samples

    def extract(self, row: Recording) -> list[Annotation]:
        return super().extract(row) + self.sustained_high(row)

    def sustained_high(self, row: Recording) -> list[Annotation]:
        unit = UNIT_WORD[self.config.time_unit]
        captions = []
        for i, name in enumerate(row.channel_names):
            if name not in self.thresholds:
                continue
            high = np.nan_to_num(row.values[i], nan=-np.inf) > self.thresholds[name]
            edges = np.diff(np.concatenate(([0], high.astype(np.int8), [0])))
            for start, end in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
                if end - start < self.min_samples:
                    continue
                text = (f"{self.config.display_name(name)} stayed above {self.thresholds[name]:g} "
                        f"{self.config.meta[name][1]} from {unit} {start} to {end}.")
                # Structural windows are (first sample, last sample), inclusive.
                captions.append(Annotation(caption_type=self.caption_type, text=capitalize(text),
                                           channel_idxs=(i,), window=(int(start), int(end) - 1)))
        return captions
```

Use it in place of `StructuralExtractor` in the level's annotator:
`Annotator([StatisticalExtractor(config), StructuralWithSustainedHigh(config, {"heart_rate": 100.0}, 10)])`.

Notes:

- Position words must match the grid: use `config.time_unit`.
- If phrasing should vary like TimeCap's own captions, keep a list of
  templates and pick one with `self._seed(row.row_id)` (deterministic per
  window), as `extractors/structural.py` does.
- Structural captions use an inclusive window end (the last sample in the
  event). TimeCap stores this convention with each caption in the child, so
  keep to it.

## Changing an existing detector a little: subclass it

For small changes, subclass the detector in the profile file instead of
writing a new one, for example to allow peaks one sample wide (see the
pitfall in `caption-families.md`):

```python
from detectors.spike import SpikeDetector


class NarrowSpikeDetector(SpikeDetector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.min_width = 0.5
```

A subclass of `StructuralDetector` (`detectors/__init__.py`) may only
return `trend`, `spike` or `spike_multi` results, because those are the
phrasings the templates have. Anything else needs an extractor as above.

## A new cross-channel caption: write a synthesizer

```python
import numpy as np

from extractors.cross_channel import CrossChannelExtractor
from synthesizers._base import CrossChannelSynthesizer
from timef.schema import Annotation


class ActiveHeartRateSynthesizer(CrossChannelSynthesizer):
    """Mean heart rate during hours with many steps, compared with the rest."""

    def synthesize(self, row, config):
        names = list(row.channel_names)
        steps, hr = row.values[names.index("steps")], row.values[names.index("heart_rate_mean")]
        active = steps > 1000
        if active.sum() < 1 or (~active).sum() < 1:
            return []
        text = (f"During the {int(active.sum())} most active hours, mean heart rate was "
                f"{np.nanmean(hr[active]):.0f} bpm, against {np.nanmean(hr[~active]):.0f} bpm otherwise.")
        return [Annotation(caption_type="cross_channel", text=text,
                           channel_idxs=(names.index("steps"), names.index("heart_rate_mean")),
                           label="active_heart_rate")]
```

Use it with `CrossChannelExtractor(config, synthesizers=[ActiveHeartRateSynthesizer()])`.
Give each synthesizer a stable `label`: it is stored with the caption and
lets people filter captions later.
