#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Deterministic synthetic datasets in the on-disk layout of the real inputs.

Each builder returns rows shaped like the HuggingFace datasets that
``mhc.dataset``, ``mhc_weekly.dataset`` and ``wesad.dataset`` load with
``load_from_disk``. No participant data is involved: every value comes from a
seeded generator, so the snapshots built from these rows can live in the
public repository.

The signals are shaped so that every caption family fires at least once
(statistical, trends, spikes, activity windows, sleep, workouts, WESAD
states). ``test_export_snapshots`` checks that coverage, so a generator change
that silently stops exercising a code path fails loudly.

Do not change these generators without regenerating the snapshots on the
commit you are comparing against; otherwise the snapshots stop describing the
reference behavior.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mhc.constants import CHANNEL_NAMES, CHANNEL_META
from wesad.constants import WESAD_CHANNEL_META, WESAD_CHANNEL_NAMES

N_MHC_CHANNELS = len(CHANNEL_NAMES)
CH = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}

STEPS_PHONE = CH["hk_iphone:HKQuantityTypeIdentifierStepCount"]
DIST_PHONE = CH["hk_iphone:HKQuantityTypeIdentifierDistanceWalkingRunning"]
FLIGHTS = CH["hk_iphone:HKQuantityTypeIdentifierFlightsClimbed"]
STEPS_WATCH = CH["hk_watch:HKQuantityTypeIdentifierStepCount"]
DIST_WATCH = CH["hk_watch:HKQuantityTypeIdentifierDistanceWalkingRunning"]
HEART_RATE = CH["hk_watch:HKQuantityTypeIdentifierHeartRate"]
ENERGY = CH["hk_watch:HKQuantityTypeIdentifierActiveEnergyBurned"]
ASLEEP = CH["sleep:asleep"]
IN_BED = CH["sleep:inbed"]
WORKOUTS = {
    name.split("HKWorkoutActivityType")[1]: idx
    for idx, name in enumerate(CHANNEL_NAMES)
    if name.startswith("workout:")
}


# --------------------------------------------------------------------------
# MHC weekly (168 hourly samples per participant-week)
# --------------------------------------------------------------------------

# (day, start hour, duration in hours, workout type)
_WEEKLY_WORKOUTS = [
    (0, 18, 1, "Walking"),
    (1, 7, 2, "Running"),
    (2, 17, 1, "Yoga"),
    (3, 12, 1, "TraditionalStrengthTraining"),
    (4, 19, 1, "Cycling"),
    (5, 10, 2, "Other"),
    (6, 9, 1, "HighIntensityIntervalTraining"),
]


def _weekly_matrix(seed: int, *, trend: float, drop_heart_rate: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(values, mask)`` with shape (168, 19), as stored on disk.

    Heart rate is stored in beats per second and active energy as mean
    cal/min per hour, because ``WeeklyMHCTransformer`` converts both.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(168)
    hour_of_day = hours % 24
    awake = (hour_of_day >= 7) & (hour_of_day < 23)

    values = np.zeros((168, N_MHC_CHANNELS), dtype=np.float32)
    mask = np.zeros((168, N_MHC_CHANNELS), dtype=np.float32)

    diurnal = np.clip(np.sin((hour_of_day - 7) / 16 * np.pi), 0, None)
    ramp = 1.0 + trend * hours / 167
    steps = (diurnal * 600 * ramp + rng.normal(0, 40, 168)).clip(0)
    steps[~awake] = 0
    steps[2 * 24 + 13] += 4000  # a clear step-count spike
    steps[5 * 24 + 11] += 3500
    values[:, STEPS_PHONE] = steps
    values[:, STEPS_WATCH] = (steps * 1.05 + rng.normal(0, 25, 168)).clip(0)
    values[:, DIST_PHONE] = values[:, STEPS_PHONE] * 0.75
    values[:, DIST_WATCH] = values[:, STEPS_WATCH] * 0.74
    values[:, FLIGHTS] = np.where(awake, rng.poisson(0.6, 168), 0)

    hr_bpm = np.where(awake, 72.0, 58.0) + rng.normal(0, 2.0, 168)
    energy_cal_min = np.where(awake, 4.0, 1.0) + rng.normal(0, 0.3, 168).clip(-0.5, 0.5)

    for day, start, duration, kind in _WEEKLY_WORKOUTS:
        span = slice(day * 24 + start, day * 24 + start + duration)
        values[span, WORKOUTS[kind]] = 1.0
        hr_bpm[span] += 45.0
        energy_cal_min[span] += 9.0
        values[span, STEPS_WATCH] += 2500.0 if kind in ("Walking", "Running") else 0.0

    sleep = ~awake
    values[:, ASLEEP] = sleep.astype(np.float32)
    in_bed = sleep.copy()
    in_bed[(hour_of_day == 22)] = True  # in bed an hour before falling asleep
    values[:, IN_BED] = in_bed.astype(np.float32)

    values[:, HEART_RATE] = hr_bpm / 60.0
    values[:, ENERGY] = energy_cal_min

    # A few missing hours on the watch channels, as in real wear gaps.
    for channel in (STEPS_WATCH, DIST_WATCH, HEART_RATE, ENERGY):
        mask[100:104, channel] = 1.0
    if drop_heart_rate:
        mask[:, HEART_RATE] = 1.0
    return values, mask


def weekly_rows() -> list[dict]:
    configs = [
        ("synthetic-user-a", "2026-01-05", 0, 0.8, False),
        ("synthetic-user-b", "2026-01-12", 1, -0.6, False),
        ("synthetic-user-c", "2026-01-19", 2, 0.0, True),
    ]
    rows = []
    for user_id, week_start, seed, trend, drop_hr in configs:
        values, mask = _weekly_matrix(seed, trend=trend, drop_heart_rate=drop_hr)
        rows.append(
            {
                "values": values,
                "mask": mask,
                "user_id": user_id,
                "week_start": week_start,
                "n_valid_days": 7,
                "n_valid_hours": int((mask == 0).all(axis=1).sum()),
                "n_data_days": 7,
            }
        )
    return rows


# --------------------------------------------------------------------------
# MHC daily (1440 minute samples per participant-day)
# --------------------------------------------------------------------------

# (start minute, duration in minutes, workout type)
_DAILY_WORKOUTS = [
    (7 * 60, 35, "Running"),
    (12 * 60 + 15, 25, "Walking"),
    (18 * 60, 45, "Yoga"),
]


def _daily_matrix(seed: int, *, trend: float) -> np.ndarray:
    """Return values with shape (19, 1440), as stored on disk."""
    rng = np.random.default_rng(seed)
    minutes = np.arange(1440)
    awake = (minutes >= 7 * 60) & (minutes < 23 * 60)

    values = np.zeros((N_MHC_CHANNELS, 1440), dtype=np.float32)
    diurnal = np.clip(np.sin((minutes - 7 * 60) / (16 * 60) * np.pi), 0, None)
    ramp = 1.0 + trend * minutes / 1439
    bursts = rng.random(1440) < 0.15
    steps = np.where(awake & bursts, diurnal * 40 * ramp + rng.normal(0, 4, 1440), 0).clip(0)
    steps[14 * 60 + 30] = 160.0  # spike
    steps[16 * 60 + 5] = 150.0
    values[STEPS_PHONE] = steps
    values[STEPS_WATCH] = (steps * 1.04).clip(0)
    values[DIST_PHONE] = steps * 0.76
    values[DIST_WATCH] = values[STEPS_WATCH] * 0.75
    values[FLIGHTS] = np.where(awake & (rng.random(1440) < 0.02), 1, 0)

    hr_bpm = np.where(awake, 70.0, 56.0) + rng.normal(0, 1.5, 1440)
    energy = np.where(awake, 1.2, 0.4) + rng.normal(0, 0.1, 1440).clip(-0.2, 0.2)
    for start, duration, kind in _DAILY_WORKOUTS:
        span = slice(start, start + duration)
        values[WORKOUTS[kind], span] = 1.0
        hr_bpm[span] += 50.0
        energy[span] += 8.0
        if kind in ("Running", "Walking"):
            values[STEPS_WATCH, span] += 120.0

    hr_bps = hr_bpm / 60.0
    hr_bps[(minutes >= 3 * 60) & (minutes < 3 * 60 + 20)] = 0.0  # watch off: zero placeholders
    values[HEART_RATE] = hr_bps
    values[ENERGY] = energy
    values[ASLEEP] = (~awake).astype(np.float32)
    in_bed = ~awake
    in_bed[22 * 60 + 30 : 23 * 60] = True
    values[IN_BED] = in_bed.astype(np.float32)
    return values


def daily_rows() -> list[dict]:
    configs = [
        ("synthetic-user-a", "2026-02-02", 10, 0.7),
        ("synthetic-user-b", "2026-02-03", 11, -0.5),
    ]
    units = [CHANNEL_META.get(name, ("", "binary", 0))[1] for name in CHANNEL_NAMES]
    rows = []
    for user_id, date, seed, trend in configs:
        values = _daily_matrix(seed, trend=trend)
        has_any = [bool(np.any(channel != 0)) for channel in values]
        nonzero = [int(np.count_nonzero(channel)) for channel in values]
        rows.append(
            {
                "values": values,
                "user_id": user_id,
                "date": date,
                "has_any_data": has_any,
                "has_any_data_shape": [N_MHC_CHANNELS],
                "minutes_nonzero_or_nan": nonzero,
                "minutes_nonzero_or_nan_shape": [N_MHC_CHANNELS],
                "channel_names": list(CHANNEL_NAMES),
                "channel_units": units,
                "total_nonwear_minutes": 20.0,
                "channel_variance": [float(np.var(channel)) for channel in values],
            }
        )
    return rows


# --------------------------------------------------------------------------
# WESAD (one row per session, 1 Hz samples)
# --------------------------------------------------------------------------

WESAD_SECONDS = 2400
# (label channel suffix, start second, end second)
_WESAD_PHASES = [
    ("baseline", 0, 800),
    ("stress", 900, 1500),
    ("amusement", 1600, 1900),
    ("meditation", 2000, 2350),
]
_WESAD_LABEL_CODES = {"baseline": 1, "stress": 2, "amusement": 3, "meditation": 4}


def _wesad_matrix(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = WESAD_SECONDS
    t = np.arange(n)
    channels = {name: np.zeros(n, dtype=np.float64) for name in WESAD_CHANNEL_NAMES}
    label_codes = np.zeros(n, dtype=np.int16)

    stress = np.zeros(n, dtype=bool)
    for phase, start, end in _WESAD_PHASES:
        channels[f"wesad:label:{phase}"][start:end] = 1.0
        label_codes[start:end] = _WESAD_LABEL_CODES[phase]
        if phase == "stress":
            stress[start:end] = True

    for axis, offset in zip("xyz", (0.1, -0.2, 0.95)):
        channels[f"wesad:chest:acc_{axis}"] = offset + rng.normal(0, 0.02, n)
        channels[f"wesad:wrist:acc_{axis}"] = offset + rng.normal(0, 0.05, n)
    chest_mag = np.sqrt(sum(channels[f"wesad:chest:acc_{a}"] ** 2 for a in "xyz"))
    wrist_mag = np.sqrt(sum(channels[f"wesad:wrist:acc_{a}"] ** 2 for a in "xyz"))
    chest_mag[[450, 1210, 1720]] += 1.2  # movement spikes
    wrist_mag[[455, 1215, 2100]] += 1.5
    channels["wesad:chest:acc_mag"] = chest_mag
    channels["wesad:wrist:acc_mag"] = wrist_mag

    channels["wesad:chest:emg"] = np.abs(rng.normal(0, 0.01, n)) + 0.02 * stress
    channels["wesad:chest:eda"] = 2.0 + 0.0008 * t + 3.0 * stress + rng.normal(0, 0.02, n)
    channels["wesad:wrist:eda"] = 0.6 + 0.0003 * t + 1.1 * stress + rng.normal(0, 0.01, n)
    channels["wesad:chest:temp"] = 33.5 + 0.0006 * t + rng.normal(0, 0.01, n)
    channels["wesad:wrist:temp"] = 32.0 - 0.0004 * t + rng.normal(0, 0.01, n)
    channels["wesad:chest:resp"] = 1.0 + 0.4 * stress + 0.2 * np.sin(t / 4) + rng.normal(0, 0.02, n)
    channels["wesad:wrist:bvp"] = 1.0 + 0.3 * stress + rng.normal(0, 0.05, n)
    channels["wesad:e4:hr"] = 72.0 + 18.0 * stress - 6.0 * (label_codes == 4) + rng.normal(0, 1.0, n)

    values = np.stack([channels[name] for name in WESAD_CHANNEL_NAMES]).astype(np.float32)
    return values, label_codes


def wesad_rows() -> list[dict]:
    rows = []
    for user_id, seed, start in (("S90", 20, 1_700_000_000.0), ("S91", 21, 1_700_090_000.0)):
        values, label_codes = _wesad_matrix(seed)
        rows.append(
            {
                "user_id": user_id,
                "date": "2026-03-01",
                "session_unix_start": start,
                "values": values.tolist(),
                "has_any_data": [True] * len(WESAD_CHANNEL_NAMES),
                "channel_names": list(WESAD_CHANNEL_NAMES),
                "channel_units": [WESAD_CHANNEL_META[name][1] for name in WESAD_CHANNEL_NAMES],
                "label_values": label_codes.tolist(),
                "label_offsets_seconds": np.arange(WESAD_SECONDS, dtype=np.float32).tolist(),
                "e4_ibi_offsets_seconds": [10.0, 10.8, 11.6],
                "e4_ibi_values_seconds": [0.8, 0.8, 0.81],
                "source_metadata_lines": ["synthetic session, no participant data"],
            }
        )
    return rows


# --------------------------------------------------------------------------
# Writing to disk in the HuggingFace ``save_to_disk`` layout
# --------------------------------------------------------------------------

def save_weekly(path: Path) -> Path:
    from datasets import Array2D, Dataset, Features, Value

    features = Features(
        {
            "values": Array2D(shape=(168, N_MHC_CHANNELS), dtype="float32"),
            "mask": Array2D(shape=(168, N_MHC_CHANNELS), dtype="float32"),
            "user_id": Value("string"),
            "week_start": Value("string"),
            "n_valid_days": Value("int32"),
            "n_valid_hours": Value("int32"),
            "n_data_days": Value("int32"),
        }
    )
    rows = weekly_rows()
    data = {key: [row[key] for row in rows] for key in features}
    Dataset.from_dict(data, features=features).save_to_disk(str(path))
    return path


def save_daily(path: Path) -> Path:
    from datasets import Array2D, Dataset, Features, Sequence, Value

    features = Features(
        {
            "values": Array2D(shape=(N_MHC_CHANNELS, 1440), dtype="float32"),
            "user_id": Value("string"),
            "date": Value("string"),
            "has_any_data": Sequence(Value("bool")),
            "has_any_data_shape": Sequence(Value("int32")),
            "minutes_nonzero_or_nan": Sequence(Value("int32")),
            "minutes_nonzero_or_nan_shape": Sequence(Value("int32")),
            "channel_names": Sequence(Value("string")),
            "channel_units": Sequence(Value("string")),
            "total_nonwear_minutes": Value("float32"),
            "channel_variance": Sequence(Value("float32")),
        }
    )
    rows = daily_rows()
    data = {key: [row[key] for row in rows] for key in features}
    Dataset.from_dict(data, features=features).save_to_disk(str(path))
    return path


def save_wesad(path: Path) -> Path:
    from datasets import Dataset, Features, Sequence, Value

    features = Features(
        {
            "user_id": Value("string"),
            "date": Value("string"),
            "session_unix_start": Value("float64"),
            "values": Sequence(Sequence(Value("float32"))),
            "has_any_data": Sequence(Value("bool")),
            "channel_names": Sequence(Value("string")),
            "channel_units": Sequence(Value("string")),
            "label_values": Sequence(Value("int16")),
            "label_offsets_seconds": Sequence(Value("float32")),
            "e4_ibi_offsets_seconds": Sequence(Value("float32")),
            "e4_ibi_values_seconds": Sequence(Value("float32")),
            "source_metadata_lines": Sequence(Value("string")),
        }
    )
    rows = wesad_rows()
    data = {key: [row[key] for row in rows] for key in features}
    Dataset.from_dict(data, features=features).save_to_disk(str(path))
    return path
