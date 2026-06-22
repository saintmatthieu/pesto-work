# pesto-work

A research workspace for one focused experiment: **can fine-tuning
[PESTO](https://github.com/SonyCSLParis/pesto) on guitar audio fix its low-string
octave errors**, making it viable as the pitch engine for a guitar tuner?

PESTO is a fast, self-supervised pitch estimator. Out of the box it tracks our guitar
corpus poorly (~66% RPA within ±50 cents vs ~99.7% for SAINT, our current tracker). The
failure is specific and diagnosable: on low strings (E2/A2) the guitar body radiates a
**weak fundamental**, so PESTO locks onto the 2nd harmonic and reports the pitch **an
octave too high**. It gets the note name right ~85% of the time but the octave wrong.
That kind of learned-prior error is the sort fine-tuning *should* be able to correct —
this repo is the cheap proof-of-concept that tests whether it actually does, before
asking anyone to record a new dataset.

> **Status: shelved (2026-06-22).** The fine-tuning pipeline was validated end-to-end
> (a 2-epoch smoke run lowers the self-supervised loss on guitar), but the decisive
> experiment — export a properly fine-tuned model and measure octave-error rate / RPA
> on the held-out benchmark — was never run. Master-branch improvements may make SAINT
> good enough. A separate finding (PESTO quantizes pitch to ~33 cents) disqualifies it
> as a *drop-in* tuner regardless, though an octave-correct estimate is easy to refine
> downstream. The tooling here is ready to resume if PESTO is revisited.

The full rationale, design decisions, and findings live in two planning docs:

- **[`pesto-training-plan.md`](pesto-training-plan.md)** — the experiment design: what's
  known, the data decision, the phased plan, and the open questions.
- **[`pesto-recording-protocol.md`](pesto-recording-protocol.md)** — how to record
  guitar takes for fine-tuning (what the **PESTO Recorder** app below is for).

> ⚠️ Both planning docs are AI-drafted and **not thoroughly reviewed** by the author —
> read them critically, as their own headers warn.

---

## Repository layout

| Path | What it is |
|---|---|
| `pesto/` | **submodule** — PESTO inference / realtime + ONNX export (fork, branch `guitar-finetune`) |
| `pesto-full/` | **submodule** — PESTO training repo (fork, branch `guitar-finetune`) |
| `pesto-android-app/` | **PESTO Test app** — live on-device pitch detection (see below) |
| `pesto-recorder/` | **PESTO Recorder app** — captures guitar takes for fine-tuning (see below) |
| `android-bench/`, `ios-bench/` | On-device CPU benchmarks (real-time factor); see their own READMEs |
| `guitarset_solo_mono/` | Materialized monophonic GuitarSet solo set: `audio/` (LFS), `pitch/`, `examples/` |
| `train_clips/` | Derived monophonic fine-tuning clips (LFS) + `guitar_train.csv` manifest |
| `*.py`, `export_models.sh` | Data prep, fine-tuning, evaluation, and acoustic-analysis scripts |

The forks' `guitar-finetune` branches carry our edits to upstream PESTO (a `gamma=7`
variable-Q CQT in the trainer to match the checkpoint, a robust audio loader, and an
ONNX-export fix). See `git log` in each submodule.

### Cloning

This repo uses **git submodules** and **Git LFS** (for `*.wav`):

```bash
git clone --recurse-submodules <repo-url>
cd pesto-work
git lfs install && git lfs pull          # fetch the audio
# if you already cloned without --recurse-submodules:
git submodule update --init
```

### Not in git (intentionally)

`recordings_inbox/` (raw recordings — large, kept local only), `cache/`,
`finetune_out/` (checkpoints), Python `venv*/`, build output, and all `*.onnx` / `*.so`
/ `*.aar` binaries are gitignored. See `.gitignore` for the full policy.

---

## The two Android apps

Both apps share the same toolchain and are deliberately minimal (single `MainActivity`,
no Gradle wrapper committed).

### Prerequisites (both apps)

- **JDK 17**
- **Android SDK** with platform **android-35** and recent build-tools, plus
  `platform-tools` (for `adb`). Point the build at it with a `local.properties` in the
  app directory:
  ```
  sdk.dir=/home/you/Android/Sdk
  ```
  (or export `ANDROID_HOME`). `local.properties` is gitignored.
- **Gradle 8.7+** (Android Gradle Plugin 8.6.0). No wrapper is committed; this repo
  ships a standalone distribution at `gradle-8.7/` (gitignored). Use either:
  ```bash
  GRADLE=../gradle-8.7/bin/gradle      # bundled distribution
  # or just `gradle` if 8.7+ is on your PATH
  ```
- A device (or emulator) on **API 26+**, with USB debugging enabled for `adb`.

### A. PESTO Test app — `pesto-android-app/` (`com.saint.pestotest`)

Runs PESTO **live on-device**: captures audio, runs the streaming ONNX model via
ONNX Runtime (`com.microsoft.onnxruntime:onnxruntime-android`, pulled from Maven),
and displays the detected pitch. You can switch between audio input sources to compare
them, and it can record what it hears.

**1. Supply the model.** The app loads `app/src/main/assets/model.onnx`, which is
gitignored (it's a 17 MB binary). Export it from the `pesto` submodule — use the
44.1 kHz / 512-sample framing the app expects:

```bash
cd pesto
PYTHONPATH=. ../venv/bin/python -m realtime.export_onnx mir-1k_g7 -r 44100 -c 512 -b 1 \
    -s ../pesto-android-app/app/src/main/assets/model.onnx
cd ..
```

(`mir-1k_g7` is PESTO's bundled stock checkpoint. To test a *fine-tuned* model, export
from your own checkpoint instead. The same `mir-1k_g7_44100_512.onnx` is what
`ios-bench/` uses, if you have it handy.)

**2. Build & install:**

```bash
cd pesto-android-app
echo "sdk.dir=$HOME/Android/Sdk" > local.properties   # first time only
$GRADLE :app:assembleDebug                              # APK under app/build/outputs/apk/debug/
$GRADLE :app:installDebug                               # or: adb install -r <that apk>
```

**3. Run:** launch **PestoTest**, grant the microphone permission, play a note, and read
the pitch. (Required permission: `RECORD_AUDIO`.)

### B. PESTO Recorder app — `pesto-recorder/` (`com.saint.pestorecorder`)

A throwaway capture tool to collect clean **monophonic** guitar takes for fine-tuning.
Captures the **MIC** source (hard-coded; chosen over raw UNPROCESSED for a measured
~+16 dB SNR gain) at **44.1 kHz mono PCM16** and writes one WAV per take. Shows a
live level/clip meter, keeps the screen awake, and lists takes newest-first. No model
or extra dependencies — pure Android.

**Build & install** (same toolchain, no model step):

```bash
cd pesto-recorder
echo "sdk.dir=$HOME/Android/Sdk" > local.properties   # first time only
$GRADLE :app:assembleDebug
$GRADLE :app:installDebug
```

**Record:** launch **PestoRecorder**, type the guitar name once (the device name and
`mic` source are appended automatically, e.g. `schecter_a41_mic.wav`), then
Record → play → Stop. Aim for peaks around −12 to −6 dBFS, never hitting CLIP. See
[`pesto-recording-protocol.md`](pesto-recording-protocol.md) for *what* to play.

**Pull the recordings** off the phone:

```bash
adb pull /sdcard/Android/data/com.saint.pestorecorder/files/recordings/
```

---

## The fine-tuning pipeline (desktop)

Python lives in `venv/` (Python 3.13; gitignored). It needs PyTorch + Lightning, Hydra,
nnAudio, ONNX Runtime, soundfile, numpy. The training code is the `pesto-full` submodule.

```
recordings_inbox/                # raw takes (local only)
  └─ prep_training_clips.py  →   train_clips/ + guitar_train.csv   (voiced/monophonic clips)
        └─ finetune.py       →   finetune_out/*.ckpt               (warm-start from mir-1k_g7)
              └─ eval_loss_compare.py / export via pesto           (compare + deploy)
```

Helpers worth knowing: `materialize_mono*.py` (build the monophonic GuitarSet set),
`verify_gamma_pipeline.py` (one-batch sanity check of the gamma=7 CQT path),
`diagnose_lowstring.py` / `forensics_e2.py` / `body_radiation*.py` (the acoustic
analysis behind the weak-fundamental finding), and `export_models.sh` (batch-export the
streaming ONNX models). Training is **fully self-supervised** — no pitch labels are ever
used; ground-truth pitch is only for evaluation.

## CPU benchmarks

`android-bench/` (NDK C++, core-pinned) and `ios-bench/` (SwiftUI) measure PESTO's
per-inference time and real-time factor on real phones; `bench_cpu.py` does the same on
the desktop. Each benchmark directory has its own README with run instructions. Headline
finding: on a budget phone (Galaxy A41) PESTO holds real-time single-threaded at a
coarse (~50 ms) hop, or multi-threaded at a fine hop.

## Licensing

⚠️ **PESTO is LGPL-3.0** (both submodules). Anything that links it or ships its weights —
notably the Test app — inherits LGPL obligations, so keep that boundary in mind before
shipping. This research repo has **no license file of its own yet**; add one before
distributing the non-PESTO code here.
