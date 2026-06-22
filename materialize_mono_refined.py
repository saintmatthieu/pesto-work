"""Refined materialization of the GuitarSet solo monophonic set (v2).

Filtering pipeline per file:
  1. monophonic frames only (exactly one string voiced), poly regions guarded.
  2. remove a window around every note onset [-50ms,+90ms] (attacks, slide-ins,
     next-note bleed).
  3. STABILITY GATE: within each surviving span, drop frames whose f0 deviates
     >40 cents from a ~64ms local median -> removes mid-span slides / fast runs /
     octave glitches (the real cause of the bogus "vibrato" flags). Mild vibrato
     around a stable centre survives (valid single-pitch data).
  4. RANGE GATE: keep only 70-1320 Hz (E2-E6) -> kills tracker artifacts.
  5. keep resulting steady sub-spans >= 150 ms.

Overwrites guitarset_solo_mono/ (baseline safe at commit 08fe00f).
"""
import csv, glob, json, os, shutil
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter

ANNOT_DIR = "/home/matthieu/Downloads/annotation"
MIC_DIR = "/home/matthieu/Downloads/audio_mono-mic"
OUT = "/home/matthieu/github/pesto-work/guitarset_solo_mono"
SR = 44100
HOP = 256 / 44100.0
NUM_STRINGS = 6
FADE = int(0.005 * SR)
GUARD_MS, ONSET_PRE_MS, ONSET_POST_MS, MIN_INTERIOR_MS = 50.0, 50.0, 90.0, 250.0
STABLE_CENTS = 40.0       # max f0 deviation from local median
STABLE_WIN = 11           # local-median window (~64 ms)
FMIN, FMAX = 70.0, 1320.0
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
EXAMPLE_FILES = ["00_BN1-129-Eb_solo", "01_Rock2-85-F_solo",
                 "02_Jazz2-187-F#_solo", "03_SS3-98-C_solo"]


def note_name(hz):
    if hz <= 0:
        return "?"
    m = int(round(69 + 12 * np.log2(hz / 440.0)))
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def dilate(mask, k):
    out = mask.copy()
    for s in range(1, k + 1):
        out[s:] |= mask[:-s]; out[:-s] |= mask[s:]
    return out


def load(jams):
    d = json.load(open(jams))
    dur = d["file_metadata"]["duration"]
    n = int(np.ceil(dur / HOP)) + 1
    voiced = np.zeros((NUM_STRINGS, n), bool)
    freq = np.zeros((NUM_STRINGS, n), np.float32)
    onsets = []
    for a in d["annotations"]:
        if a["namespace"] == "pitch_contour":
            s = int(a["annotation_metadata"]["data_source"])
            for t, v in zip(a["data"]["time"], a["data"]["value"]):
                if v.get("voiced") and v.get("frequency", 0) > 0:
                    i = int(round(t / HOP))
                    if 0 <= i < n:
                        voiced[s, i] = True; freq[s, i] = v["frequency"]
        elif a["namespace"] == "note_midi":
            onsets += [o["time"] for o in a["data"]]
    return n, voiced, freq, onsets, dur


def base_spans(voiced, onsets, n):
    ns = voiced.sum(0)
    keep = (ns == 1) & ~dilate(ns >= 2, int(round(GUARD_MS / 1000 / HOP)))
    pre, post = int(round(ONSET_PRE_MS/1000/HOP)), int(round(ONSET_POST_MS/1000/HOP))
    for t in onsets:
        c = int(round(t / HOP))
        keep[max(0, c - pre):min(n, c + post)] = False
    return keep


def runs(mask, min_len):
    out, start = [], None
    for i in range(len(mask) + 1):
        on = mask[i] if i < len(mask) else False
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def fade(x):
    x = x.astype(np.float32).copy()
    k = min(FADE, len(x) // 2)
    if k > 0:
        r = np.linspace(0, 1, k, dtype=np.float32)
        x[:k] *= r; x[-k:] *= r[::-1]
    return x


def main():
    for sub in ("audio", "pitch"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    shutil.rmtree(os.path.join(OUT, "examples"), ignore_errors=True)
    for sub in ("examples", "examples/steady", "examples/rejected_sweep", "examples/lowpitch"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    mf = open(os.path.join(OUT, "manifest.csv"), "w", newline="")
    mw = csv.writer(mf)
    mw.writerow(["clip", "source", "start_s", "end_s", "dur_s", "string", "median_hz", "note", "max_dev_c"])
    al = open(os.path.join(OUT, "audio_list.txt"), "w")

    all_freqs, low_clips, steady_clips, rej_clips = [], [], [], []
    tot_clips = tot_dur = 0.0
    n_files = 0
    min_frames = int(round(MIN_INTERIOR_MS / 1000 / HOP))

    for jams in sorted(glob.glob(os.path.join(ANNOT_DIR, "*_solo.jams"))):
        stem = os.path.basename(jams)[:-5]
        mic = os.path.join(MIC_DIR, stem + "_mic.wav")
        if not os.path.exists(mic):
            continue
        sr, audio = wavfile.read(mic)
        if audio.ndim > 1:
            audio = audio.mean(1)
        audio = audio.astype(np.float32) / 32768.0
        n, voiced, freq, onsets, dur = load(jams)
        keep = base_spans(voiced, onsets, n)

        chunks, f0_chunks = [], []
        for (a, b) in runs(keep, 1):
            st = int(np.argmax(voiced[:, a:b].sum(1)))
            f0 = freq[st, a:b].astype(np.float64)
            lm = median_filter(f0, size=STABLE_WIN, mode="nearest")
            dev = np.abs(1200 * np.log2(np.maximum(f0, 1e-6) / np.maximum(lm, 1e-6)))
            ok = (dev < STABLE_CENTS) & (f0 > FMIN) & (f0 < FMAX)
            # rejected sweeps (for verification examples)
            for (ra, rb) in runs(~ok, min_frames):
                rej_clips.append((float(np.ptp(f0[ra:rb])), mic,
                                  int((a+ra)*HOP*sr), int((a+rb)*HOP*sr), stem))
            # kept steady sub-spans
            for (sa, sb) in runs(ok, min_frames):
                s0, s1 = int((a+sa)*HOP*sr), int((a+sb)*HOP*sr)
                seg = audio[s0:s1]
                if len(seg) < 2 * FADE:
                    continue
                sub_f0 = f0[sa:sb]
                med = float(np.median(sub_f0))
                maxdev = float(dev[sa:sb].max())
                chunks.append(fade(seg)); f0_chunks.append(sub_f0)
                all_freqs.append(sub_f0)
                tot_clips += 1
                steady_clips.append((maxdev, mic, s0, s1, stem))
                low_clips.append((med, mic, s0, s1, stem))
                mw.writerow([f"{stem}.wav", stem, f"{(a+sa)*HOP:.3f}", f"{(a+sb)*HOP:.3f}",
                             f"{(sb-sa)*HOP:.3f}", st, f"{med:.1f}", note_name(med), f"{maxdev:.0f}"])
        if not chunks:
            continue
        n_files += 1
        concat = np.concatenate(chunks)
        tot_dur += len(concat) / sr
        wavfile.write(os.path.join(OUT, "audio", stem + ".wav"), sr,
                      (np.clip(concat, -1, 1) * 32767).astype(np.int16))
        al.write(f"audio/{stem}.wav\n")
        f0cat = np.concatenate(f0_chunks); t = np.arange(len(f0cat)) * HOP
        np.savetxt(os.path.join(OUT, "pitch", stem + ".csv"),
                   np.column_stack([t, f0cat]), delimiter=",", fmt="%.5f")
    mf.close(); al.close()

    def dump(clips, sub, key, rev, n=8, lab=lambda c: f"{c[0]:.0f}"):
        for j, c in enumerate(sorted(clips, key=key, reverse=rev)[:n]):
            mic, s0, s1, stem = c[1], c[2], c[3], c[4]
            sr, a = wavfile.read(mic)
            if a.ndim > 1:
                a = a.mean(1)
            wavfile.write(os.path.join(OUT, "examples", sub, f"{j}_{lab(c)}_{stem}.wav"),
                          sr, a[s0:s1].astype(np.int16))

    dump(steady_clips, "steady", key=lambda r: r[0], rev=False)            # most stable
    dump(rej_clips, "rejected_sweep", key=lambda r: r[0], rev=True,        # biggest sweep dropped
         lab=lambda c: f"{c[0]:.0f}Hzrange")
    dump(low_clips, "lowpitch", key=lambda r: r[0] if r[0] > 0 else 1e9, rev=False,
         lab=lambda c: f"{note_name(c[0])}_{c[0]:.0f}Hz")
    for stem in EXAMPLE_FILES:
        src = os.path.join(MIC_DIR, stem + "_mic.wav")
        flt = os.path.join(OUT, "audio", stem + ".wav")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, "examples", stem + "__ORIGINAL.wav"))
        if os.path.exists(flt):
            shutil.copy(flt, os.path.join(OUT, "examples", stem + "__MONOFILTERED.wav"))

    freqs = np.concatenate(all_freqs)
    print(f"source solo files: {n_files}")
    print(f"kept steady spans: {int(tot_clips)}")
    print(f"kept audio:        {tot_dur:.1f} s  ({tot_dur/60:.1f} min)   "
          f"[v1 50.8 -> onset-trim 23.5 -> +stability now]")
    print(f"max-deviation of kept frames: <= {STABLE_CENTS:.0f} cents (steady by construction)")
    print(f"\npitch coverage (kept frames, {len(freqs)}):")
    for lab, lo, hi in [("<A2(low!)", 0, 110), ("A2-D3", 110, 147), ("D3-G3", 147, 196),
                        ("G3-C4", 196, 262), ("C4-G4", 262, 392), (">G4", 392, 1e4)]:
        c = np.mean((freqs >= lo) & (freqs < hi))
        print(f"   {lab:10} {100*c:5.1f}%  {'#'*int(50*c)}")
    print(f"   below 110 Hz: {100*np.mean(freqs<110):.1f}%  (low-string source still needed)")
    print(f"\nexamples: steady/ (kept), rejected_sweep/ (slides the gate removed - verify), "
          f"lowpitch/, *__ORIGINAL vs __MONOFILTERED")


if __name__ == "__main__":
    main()
