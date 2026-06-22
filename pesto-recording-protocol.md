# CAUTION - Not thoroughly reviewed!
If you find some things questionable when reading this, please do not think "he must have had a good reason to write this". AI wrote this, not me, and I didn't review it properly.

# Guitar recording protocol (PESTO fine-tune)

> **Status (2026-06-22): shelved.** Master-branch improvements may already make SAINT
> good enough, so the PESTO fine-tune campaign is on hold. This document is kept as a
> record and is updated to match the final tooling, in case it's revisited.

**Goal:** capture clean, **monophonic** guitar notes (especially the low E/A, where
PESTO's missing-fundamental octave errors bite) on your own devices, to fine-tune
PESTO out of those errors. The existing benchmark stays **held out** as the test set —
do **not** record the benchmark guitars/phones for training.

**You write zero labels.** PESTO trains fully self-supervised (its objective compares
pitch-shifted/augmented copies of each frame — see `cross_entropy_note.md` /
`pesto-training-plan.md`), so no per-file or per-note pitch labels are needed. You just
record monophonic playing and name the file by guitar; everything else (silence
trimming, voiced/monophonic segmentation) is derived automatically. Ground-truth pitch
is only needed to *evaluate* a fine-tuned model, and there we use a tracker (pYIN) on
clean segments or the held-out benchmark — never to train.

---

## Capture: the PESTO Recorder app (MIC)

Record with the **PESTO Recorder** app on the phone (`com.saint.pestorecorder`). The
app captures the **MIC** source (hard-coded) at 44.1 kHz mono. MIC was chosen over raw
UNPROCESSED by measurement:

- An **unplugged electric** (and any quiet acoustic source) is faint at the phone. On
  UNPROCESSED the same low-E pluck peaked at **−61 dBFS** and rode only **14.5 dB**
  above the noise floor — the decay tail fell into quantization noise within ~2 s.
- On **MIC** the pluck peaked at **−36 dBFS** and rode **30.6 dB** above the floor
  (pitch-clarity 0.90 vs 0.69). The *signal* rose +24 dB while the *floor* rose only
  +10 dB → a **real +16 dB SNR gain**, which digital gain alone cannot produce.
- Cost: MIC's AGC pumps the noise floor up ~10 dB and is time-varying. That doesn't
  hurt the **pitch** path — PESTO normalises each frame (layernorm), SAINT is
  level-invariant — and it matches a tuner that ships on MIC. (`voicerec` was worst:
  pumped floor + low gain + noisiest tail.) Evidence:
  `pesto-work/recordings_inbox/source_envelope_compare.png`.

**Per take:** watch the level meter — aim for peaks around **−12 to −6 dBFS**, never
hitting the red **CLIP** indicator. The app keeps the screen awake while focused and
lists every take (newest first) under the Record button.

## Using the app

A take is characterised by the **guitar only** — you type the guitar name once; the
device and source are appended automatically. Just play; variety in pluck style,
dynamics and position is welcome but is captured *naturally across takes*, not logged
per file.

**File naming (the app does it for you):**

```
<guitar>_<device>_mic.wav
e.g.  schecter_a41_mic.wav,  martin_a41_mic.wav
```

- `<device>` is auto-filled from the phone model; source is fixed to `mic`.
- Repeat takes of the same guitar get `_2`, `_3` … appended automatically.

## What to play

The one hard rule is **monophonic — one string sounding at a time. No chords or
strums** (PESTO assumes one pitch per frame; polyphonic frames are dropped).

Within that, record freely and varied — all of these are useful:

- **Open strings**, especially the low ones (E2 82 Hz, A2 110 Hz — the failure region),
  rung out fully.
- **Tuning gestures**: pluck and turn the peg so the pitch glides. This is a target
  deployment condition (the tuner must read while you tune) and self-supervision
  handles the continuously-changing pitch without any labels.
- **Fretted single notes** across the range — they fill in pitches between the open
  strings and add timbral variety. (No longer excluded: with self-supervised training
  there's no fixed-note-order labelling to break.)
- Vary **pluck tool** (flesh vs pick/nail), **dynamics** (soft vs loud) and **position**
  (near vs far from the bridge) — these change the harmonic envelope (hence
  fundamental strength, the failing variable). Mute or let the other strings ring,
  both are fine.

**How to play each note:** start recording, leave **~1 s of silence** (used to estimate
the noise floor), then play. **Let each note ring until you can no longer hear its
pitch** — do not damp early; the quiet decay tail is exactly the operating condition the
model must handle. Leave a beat of silence between notes.

Standard tuning only for now; bass/ukulele are a later round.

## Workflow

1. **Record one short take** and send it to me — pull with
   `adb pull /sdcard/Android/data/com.saint.pestorecorder/files/recordings/`.
2. I run the prep (below) and confirm it extracts clean, correctly-pitched monophonic
   material before you batch the rest.
3. Batch-record more.
4. I fold the prepped clips into the fine-tune (`pesto-work/finetune.py`,
   warm-started from `mir-1k_g7`, `gamma=7` CQT).

## What I derive automatically (so you don't)

- **Voiced + monophonic segmentation** (`pesto-work/prep_training_clips.py`): keep only
  frames that are loud enough *and* clearly periodic (single pitch), tracking the local
  noise floor (MIC's pumped floor isn't stationary). Voiced segments are concatenated
  with short fades into ~20 s chunks (the CQT's lowest-frequency kernel needs >~1.5 s of
  input). Silence, polyphonic, and non-pitched frames are dropped.
- **No pitch labels for training** — the objective is self-supervised.
- **Evaluation pitch** (only when scoring a model): a pitch tracker (pYIN) on clean
  monophonic segments, plus the held-out benchmark for octave-error rate / RPA.
