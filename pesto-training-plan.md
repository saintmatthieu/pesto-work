# CAUTION - Not thoroughly reviewed!
If you find some things questionable when reading this, please do not think "he must have had a good reason to write this". AI wrote this, not me, and I didn't review it properly.

# PESTO fine-tuning — proof-of-concept plan (for review)

> **RECOMMENDATION (2026-06-16): shelve — don't run the recording campaign (pending sign-off).**
> Verification of PESTO's pitch *resolution* found a disqualifier the fine-tune
> cannot fix: the exported model (and the continuous Python "alwa" model) quantize
> pitch to **3 bins/semitone = 33.3 cents** (±16.7 ¢ worst case). On a real note it
> tracks (G3) it lands ~12 ¢ off an autocorrelation reference with ~8 ¢ jitter —
> vs SAINT's **7 ¢ RMS / ~1.5 ¢ floor** (autocorr + 4× upsampling). A guitar tuner's
> core spec is fine resolution; PESTO is architecturally a coarse classifier. The
> paper's headline metric (RPA @ **50 ¢** tolerance) is looser than one PESTO bin, so
> it never exposes this. `scripts: bench_cpu.py`, `android-bench/` + the resolution
> probes in this session. **Scorecard:** accuracy (octave errors on low strings —
> *maybe* fixable by training); **CPU — measured on a budget phone (Galaxy A41 /
> Helio P65): viable only multi-threaded.** 1-thread is over real-time (little core
> 2.7–5.4×; big core only fits the coarse hop). **fp32 + 4 threads holds real-time**
> (PACED RT 0.66–0.77 @ 11.6 ms, 0.39 @ 23 ms). int8 (dynamic) and NNAPI both made it
> *slower* on this SoC — dead ends. **Coarser hop helps a lot:** at a 50 ms hop (fine
> for a tuner — SAINT's delay is ~175 ms) a *single big-core thread* holds real-time
> (RT 0.55), so no 4-thread pool needed — just one inference thread on a big core.
> RT keeps falling with hop but with diminishing returns (floor ~0.4 single-thread,
> CQT cost scales with chunk; ~40–50 ms is the sweet spot). Still heavier than SAINT's
> <1% of one core, but the single-thread@50ms path is simple. A little core alone
> (~62 ms/inf) still can't, so a big core or multiple threads is required. resolution (33 ¢ — fine *if* you refine downstream, per the
> later reframe); LGPL (own inference + weights needed). Keep SAINT.
> The plan below is retained for record / in case a future finer-binned model revisits it.

> **UPDATE (2026-06-18): recording campaign is being pursued anyway, to test the
> octave-error fix in isolation.** Rationale (yours): a 33 ¢-quantised estimate that
> is *octave-correct* is easy to refine downstream, so the octave fix is worth proving
> even though resolution alone disqualifies PESTO as a drop-in. Tooling built this
> session:
> - **Recorder app** (`pesto-work/pesto-recorder/`, throwaway, not shipped) — one
>   Record→Stop = one 6-string pass; structured fields name the file; live level/clip
>   meter; recordings list. See `pesto-recording-protocol.md`.
> - **Capture source decided = MIC, not UNPROCESSED.** Measured on the A41 with an
>   unplugged electric (a use case we must support): UNPROCESSED is too quiet (low-E
>   pluck −61 dBFS, only 14.5 dB over the floor, tail dies in ~2 s); **MIC gives a real
>   +16 dB SNR gain** (−36 dBFS, 30.6 dB over floor, clarity 0.90 vs 0.69) — signal +24
>   dB while floor +10 dB, which digital gain can't fake. AGC pumps the floor ~10 dB
>   but that doesn't hurt the pitch path (PESTO layernorm / SAINT level-invariant) and
>   matches a MIC-shipped tuner. `voicerec` rejected. Plot:
>   `pesto-work/recordings_inbox/source_envelope_compare.png`.
> - **`other strings muted|ringing`** added as a 4th performance knob (memory aid +
>   real spectral contrast). This reverses the old protocol's "always let them ring."

> **UPDATE (2026-06-22): shelved again — master-branch improvements may make SAINT
> good enough.** What changed since 06-18, and what was actually proven:
> - **Recorder simplified** to **guitar-only** naming — `<guitar>_<device>_mic.wav`
>   (device auto-filled, source fixed to `mic`, `_2/_3` on repeats). The structured
>   tool/dynamics/pos/other-strings fields from the 06-18 note were **removed** (too
>   much to abide by; redundancy across the 16 combinations anyway). Variety is now
>   captured naturally across takes. See the rewritten `pesto-recording-protocol.md`.
> - **Smoke fine-tune RAN** (`pesto-work/finetune.py`): warm-start from `mir-1k_g7`
>   loads cleanly (`strict=False`; only the obsolete `confidence` head is skipped),
>   2 epochs self-supervised on ~4 min of guitar clips, CPU. The objective dropped
>   on-domain (equivariance −62%, shift-entropy −2.5%). This **validates the pipeline
>   end-to-end**; it is **not** an octave-fix result (4 min / 2 epochs is far too
>   little). Confirmed training is label-free; absolute pitch auto-calibrates from a
>   synthetic tone.
> - **`gamma=7` CQT restored** in the trainer: the repo had silently swapped PESTO's
>   variable-Q CQT for plain nnAudio (no gamma) — a low-register mismatch with the
>   checkpoint. Ported the inference repo's CQT into `pesto-full` (numerically
>   identical, max abs diff 0.0), so the training front-end now matches the checkpoint
>   and deployment exactly.
> - **Android test app extracted** to its own **LGPL-3** repo (`pesto-android-testapp`)
>   with a committed Gradle wrapper, CI, and `LICENSING.md` — kept out of the MIT
>   master (PESTO is LGPL-3; the LGPL boundary is the repo boundary).
> - **Never run:** the verdict step — export a *properly* fine-tuned model and compare
>   octave-error rate / RPA vs stock on the held-out benchmark. Tooling is ready to
>   resume if PESTO is revisited.

**Status:** shelved (see 2026-06-22 update). The smoke fine-tune validated the
pipeline; the actual proof — does fine-tuning fix the low-string octave errors on the
held-out benchmark — was not run. Goal of the exercise (retained for record): cheap,
honest proof of whether fine-tuning PESTO on guitar data fixes its low-string failure,
before asking the team to record new samples.

---

## 1. What we already know (established this session)

- **PESTO is integrated** as benchmark algorithm `pesto` and in the TestApp
  (`--pesto`), behind `SAINT_WITH_PESTO`. See `pesto-benchmark-results.md`.
- **Raw PESTO loses badly on our corpus:** RPA ≈ 66% within ±50 cents vs SAINT's
  99.7%; AUC 0.81 vs 0.87.
- **The integration is sound, not buggy:** we reproduced PESTO's *published*
  MIR-1K number (96.0% vs 96.1% paper) and our streaming-ONNX path scores ~95% on
  MIR-1K. So the failure on guitar is real, not a wrapper artifact.
- **The failure is one specific thing — missing-fundamental octave errors:**
  - Diagnostic (`pesto-work/diagnose_lowstring.py`): a synthetic harmonic stack
    **with** its fundamental is tracked perfectly at every pitch incl. E2 (0 cents);
    **remove the fundamental** and it jumps exactly +1 octave at *every* pitch,
    confidence 1.00.
  - On real corpus E2 files the fundamental is ~30 dB below the 2nd harmonic, so
    the model locks onto the 2nd harmonic. **Verified cause (forensics_e2.py):**
    this is *source-side* — the acoustic guitar body radiates inefficiently below
    its ~90–100 Hz resonances, so the radiated/recorded low-E fundamental is
    genuinely weak (resonances near 165/330 Hz dominate); pluck position likely
    contributes. It is **not** a microphone/chain high-pass: a 56 Hz room drone
    survives at the *same* level as the 82 Hz fundamental, which a high-pass that
    suppressed 82 Hz could not allow. (An earlier draft wrongly blamed phone-mic
    rolloff.) The weak fundamental is therefore intrinsic to the instrument — a
    tuner must handle it regardless of mic.
  - On the benchmark the model gets the **note name** right ~85% of the time
    (chroma) but the **octave** wrong → drags pitch accuracy to ~66%.
- **This is the most fixable kind of failure:** the capability is already in the
  network (it nails E2 *with* fundamental); the wrong-octave is a *learned prior*
  inherited from vocal training data. PESTO's own paper (Table 3) shows their
  invariance loss exists specifically to suppress cross-domain octave errors.

**Conclusion going in:** the mechanism is learnable. The open question is whether
fine-tuning on *available* guitar data actually moves it on *our* benchmark.

---

## 2. The data decision

**Hard constraint: PESTO is monophonic.** Its self-supervised objective assumes
**one pitch per CQT frame** (the paper trains on isolated MIR-1K vocals).
Polyphonic frames (chords) make the equivariance objective and the single-f0
readout ill-defined. So training audio must be monophonic.

| Source | Monophonic? | Spectral envelope | Verdict |
|---|---|---|---|
| `audio_mono-mic` **solo** | mostly (single-note improv) | **body-radiated** — real weak low-E fundamental, deployment-close | **chosen** |
| `audio_mono-mic` **comp** | no — chords/polyphony | body-radiated | excluded (polyphonic) |
| hex pickup **original** | yes (one string/channel) | **string motion, body bypassed → fundamental too strong** | **rejected** |
| hex pickup **debleeded** | yes | string motion + de-bleed artifacts | rejected (listened) |
| phone-mic low strings | yes (one note at a time) | body-radiated, weak/absent fundamental | the real target (needs recording) |

**Decisive finding — hex pickup is the wrong domain (verified, then confirmed by
ear):** a hexaphonic pickup senses *string displacement directly* and **bypasses
the guitar body's radiation filter**, whereas a microphone captures the
*body-radiated* sound. The model's failure is driven by the body-radiated weak
fundamental (§1), so the pickup — which keeps a strong fundamental — represents the
*wrong* condition. Confirmed by A/B on `05_SS3-98-C_solo` (mic vs hex): the spectral
contour of the same note differs markedly. **→ No training on hex strings.** (This
also retires the earlier "use hex for clean monophony + augment" idea.)

**Listening verdict (yours):** debleeded unusable (artifacts + residual bleed); hex
original has the wrong envelope; **solo mic is the source to use.**

**Why solo mic, despite imperfect monophony:** monophony matters (PESTO assumes one
pitch/frame), and the *comp* files are chords → excluded. The *solo* files are
single-note improv — mostly monophonic — and, crucially, carry the **real radiated
envelope** (weak low-string fundamental) that the experiment needs. Per-string
`pitch_contour` annotations let us optionally **filter to frames where only one
string is active**, tightening monophony. Trade-off: solo mic is ~half the corpus
(~1–1.5 h) and one recording setup, but it is the only GuitarSet audio that is both
usable for a monophonic model *and* spectrally representative.

**Chosen source:** `audio_mono-mic` **solo only** (monophonic-frame filtered via
annotations). Hex (both variants) and comp mic are out.

**CRITICAL FINDING (after materializing — `pesto-work/materialize_mono.py`):** the
monophonic solo set (180 files → 10,696 spans, **50.8 min**, in
`pesto-work/guitarset_solo_mono/`) **barely covers the low strings — the failure
region.** Pitch coverage of kept frames: **1.2% below 110 Hz, ~0% at E2 (82 Hz)**;
the bulk is C4–G4. Soloing happens mid/high. The low strings *do* appear in the
**comp** files (low-E/A voiced in 75% of frames) but **86.7% of those are
polyphonic** (chord roots) → excluded. So GuitarSet has essentially **no monophonic
E2/A2 content**, and PESTO's ±5-semitone pitch-shift augmentation can't bridge to it
(it translates the pattern, fundamental intact). → Fine-tuning on solo-mono alone
would be a **false negative for the low-string fix**. A dedicated low-string source
is required (see §4).

---

## 3. Tooling already in place

- `pesto-full` cloned at `pesto-work/pesto-full` (training repo).
- Training deps installed in `pesto-work/venv` (lightning 2.6, hydra, nnAudio 0.3.4
  — no `np.float` issue). CPU-only box (no GPU; 24 cores).
- `mir-1k_g7.ckpt` confirmed to be a clean Lightning checkpoint whose `encoder.*`
  weights map onto pesto-full's module → **warm-start by `load_state_dict`**.
- MIR-1K dataset downloaded (for sanity-checking no catastrophic forgetting).
- Benchmark + ONNX export + eval scripts all working.

---

## 4. Experimental design (how we avoid fooling ourselves)

The naive plan ("fine-tune on whatever GuitarSet audio, re-run benchmark") has a
real false-negative risk: the training data must actually contain the *body-radiated
weak fundamental* that breaks the model, or we'd conclude fine-tuning fails when
really the data lacked the failure. Hex (string-direct, strong fundamental) would
trigger exactly that false negative — which is the data-domain reason it's out, on
top of the spectral mismatch confirmed by ear. Design accordingly:

**Training data (revised after the §2 coverage finding):** the set must cover the
low strings *monophonically* with a *radiated* (weak-fundamental) envelope.
GuitarSet gives us the mid/high half for free but not the low strings — so we add a
low-string source:
1. **`audio_mono-mic` solo, monophonic-frame-filtered** — 50.8 min, real radiated
   envelope, **mid/high register** (C4–G4 bulk). Keeps the model good across the
   upper range / guards against forgetting. Materialized.
2. **Low-string source (the part that actually tests the fix)** — note the original
   "synthesize from GuitarSet" plan is **blocked** (see below):
   - **(A-fail) Measure body-radiation filter from GuitarSet** — TRIED
     (`body_radiation.py`, cross-spectral `H=Pxy/Pxx` + coherence). The method is
     valid where there's signal (coherence 0.86–0.89 at 330–1000 Hz) but
     **coherence is ~0 below 130 Hz (0% of bins >0.5)** — solos play no low notes,
     comp lows are polyphonic — so the radiation rolloff is **unmeasurable from
     GuitarSet**, and the emulated low-E shows no fundamental suppression. Dead end.
   - **(A1) Physics-designed filter:** impose a designed low-shelf/high-pass
     calibrated to the *measured* real envelope (`forensics_e2.py`: real mic low-E
     H1 ≈ −30 dB below H2) onto hex comp low-E/A channels (which cover the pitch
     range, isolated per channel). No recording, but a *designed* curve + hex bleed
     — a synthetic approximation, not measured truth.
   - **(B) Record (now the clean answer):** a **small** targeted session — a handful
     of low notes per guitar, plucked monophonically, neighbours ringing, through a
     phone (and optionally a simultaneous DI to *measure* the real radiation filter
     for reuse). ~10 min of recording, not a corpus. The experiment has shown free
     data cannot supply this, so this is justified.
3. **Fundamental-suppression augmentation** — randomized low-shelf/notch around f0
   (and/or pluck-comb `sin(πβf/f0)` shaping) to vary the envelope. NB: this is
   **not** a phone-mic high-pass — that hypothesis was disproven (§1); the effect
   modeled is instrument
   radiation, present regardless of mic.

**Frame-quality filtering (from auditioning the materialized set):** the monophonic
mask keeps whole spans, but **~45% of kept frames lie within ±60 ms of a span edge**,
carrying attack transients, slide-ins (glissando, ~7% of notes), and next-note attack
bleed — the per-string tracker labels onsets ~20–50 ms late, so the label-anchored
guard under-trims the tail. Fix: **erode each kept span ~70 ms at both ends and
require ≥150 ms of remaining interior**. This also drops short notes (24% of notes
<150 ms). Yield: 55 → 19 min of clean steady-state frames. Vibrato (~8% of notes,
**not** labelled — derived from `pitch_contour`) is kept by default (each frame is
still a single valid pitch) but can be excluded for steady-tone purity. **These same
rules are the recording spec for the low-string session (B): sustained single plucks,
let ring, no slide-in, minimal vibrato, >~300 ms.**

**Self-supervised:** labels are never used in training; GuitarSet `pitch_contour`
(per-string f0) is used only for validation metrics.

**Warm-start:** initialize from `mir-1k_g7` and fine-tune, so a few epochs can move
the needle (vs ~50 from scratch).

---

## 5. Phased plan (each phase gates the next)

**Phase 0 — Smoke (≈30–60 min CPU, free).**
Goal: prove the pipeline turns on this box. Tiny subset (~8 clips), 2–3 epochs,
`trainer=cpu`. Success = loss decreases, checkpoint written, validation RPA logged.
*No conclusions drawn — just "it runs."* This is also the "what is training like"
walkthrough you wanted.

**Phase 1 — Targeted proof (the cheap experiment).**
Fine-tune from `mir-1k_g7` on **`audio_mono-mic` solo** (§4, monophonic-frame
filtered; augmentation optional), warm-start, enough epochs to converge on
validation. Then:
- re-run `diagnose_lowstring.py` → do the synthetic missing-fundamental octave
  errors shrink?
- export → ONNX → run the guitar benchmark → compare **octave-error rate / RPA**
  vs stock `mir-1k_g7`.
- sanity check: still ~OK on MIR-1K (no catastrophic forgetting).

**Decision gate:**
- **Octave errors drop materially** (e.g. RPA 66% → 80%+ or octave gap → near 0):
  → proof that domain fine-tuning fixes the mechanism. Purpose-recorded real-guitar
  data (radiated, naturally weak fundamental — better matched than hex) is then
  justified → bring it to the team.
- **No movement:** → either the data still lacks the failure case, or there's a
  deeper limit. We learn this for ~a day of compute, before anyone records.

**Phase 2 — only if Phase 1 is positive and you want it.**
Train a proper candidate (possibly on a rented GPU for speed), wrap it in SAINT's
median-filter + smoother for an apples-to-apples live feel, re-benchmark, and scope
deployment (own inference for LGPL; CPU budget on Android).

---

## 6. Cost / time / risks

- **Compute:** CPU-only here. CQT frames are cached after epoch 1, so epochs are
  cheap once cached; the one-time CQT precompute over ~1–1.5 h of solo-mic audio is
  the slow part (much less than the old hex plan). Phase 0 is minutes. Phase 1 is
  plausibly a few hours on CPU; a few-dollar cloud GPU would cut it to well under
  an hour if we want.
- **Disk:** none needed — `audio_mono-mic` is already local. (Hex zip moot.)
- **Risks:** (a) false negative from data lacking the failure case → addressed by
  choosing solo mic (real radiated weak fundamental), not hex; (b) warm-start
  mismatch → verified by the MIR-1K forgetting check; (c) solo mic is one setup,
  ~1–1.5 h, mostly-monophonic → acceptable for a proof, flagged for Phase 2;
  (d) overfit to GuitarSet timbre → acceptable for a proof.
- **CPU (measured, `bench_cpu.py`):** raw inference ~1.25 ms; at a 10 ms hop the
  realistic *paced* duty cycle is ~40% of a core (the governor downclocks in the
  idle gap), but a **coarser hop fixes this** — duty drops ~linearly to **~21% @ 23 ms
  and ~14% @ 35 ms**, and PESTO locks within ~one frame so latency stays ≈ the hop
  (~35 ms ≪ the ~100 ms a tuner can tolerate). So CPU is **not a blocker** for a
  briefly-foregrounded tuner (still ~15–20× SAINT's <1%, but acceptable in absolute
  terms; weakest phone little-cores worth a quick on-device confirm; int8 adds 2–4×).
- **What this does NOT settle even if positive:** the need for our own inference
  implementation + own weights (LGPL). That remains a separate gate for shipping.

---

## 7. Decisions I need from you before running anything

1. **Low-string source (the real decision now):** solo-mono covers only mid/high
   (§2 finding). To test the low-string fix we need E2/A2 monophonic data —
   **(A) synthesize** from hex low strings + body-radiation filter (cheap, no
   recording, my recommendation for the POC), or **(B) record** a short low-string
   session. (A)-first, then (B) if it shows promise?
2. **Materialized set:** solo-mono is on disk (`pesto-work/guitarset_solo_mono/`,
   50.8 min) with A/B + low-pitch examples to audition. No download needed.
3. **Phase 1 compute:** CPU here, or a cheap cloud GPU?
4. **Green light for Phase 0** (free smoke run on what we have) now, or build the
   synthesized low-string set (A) first so Phase 1 can actually test the fix?

Nothing runs until you say go.
