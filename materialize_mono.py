"""Materialize the monophonic-only training set from GuitarSet *solo* mic
recordings, using the per-string pitch_contour annotations to keep only frames
where exactly one string sounds (see monophonic_filter.py for the criterion).

Output (under OUT):
  audio/<stem>.wav      one wav per solo file = its kept spans concatenated
                        (5 ms fades at joins), 44.1 kHz mono. Listenable + the
                        training input.
  pitch/<stem>.csv      sidecar f0 contour (time,freq @ native 5.8 ms hop) of the
                        sounding string over the kept timeline. INFORMATIONAL —
                        will be re-aligned to the 10 ms CQT hop when we wire
                        validation; training itself is self-supervised.
  examples/             a few ORIGINAL solo mics + their filtered versions for A/B,
                        plus the lowest-pitch kept clips for focused listening.
  manifest.csv, README.txt, audio_list.txt
"""
import csv
import glob
import json
import os
import shutil

import numpy as np
from scipy.io import wavfile

import sys
sys.path.insert(0, os.path.dirname(__file__))
from monophonic_filter import HOP, GUARD_MS, MIN_SPAN_MS, dilate, NUM_STRINGS

ANNOT_DIR = "/home/matthieu/Downloads/annotation"
MIC_DIR = "/home/matthieu/Downloads/audio_mono-mic"
OUT = "/home/matthieu/github/pesto-work/guitarset_solo_mono"
SR = 44100
FADE = int(0.005 * SR)         # 5 ms
EXAMPLE_FILES = ["00_BN1-129-Eb_solo", "01_Rock2-85-F_solo",
                 "02_Jazz2-187-F#_solo", "03_SS3-98-C_solo"]


def note_name(hz):
    if hz <= 0:
        return "?"
    m = int(round(69 + 12 * np.log2(hz / 440.0)))
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[m % 12]}{m // 12 - 1}"


def load_string_grids(jams_path):
    d = json.load(open(jams_path))
    dur = d["file_metadata"]["duration"]
    n = int(np.ceil(dur / HOP)) + 1
    voiced = np.zeros((NUM_STRINGS, n), bool)
    freq = np.zeros((NUM_STRINGS, n), np.float32)
    for a in d["annotations"]:
        if a["namespace"] != "pitch_contour":
            continue
        s = int(a["annotation_metadata"]["data_source"])
        for t, v in zip(a["data"]["time"], a["data"]["value"]):
            if v.get("voiced") and v.get("frequency", 0) > 0:
                i = int(round(t / HOP))
                if 0 <= i < n:
                    voiced[s, i] = True
                    freq[s, i] = v["frequency"]
    return n, voiced, freq, dur


def kept_spans(voiced):
    n_sounding = voiced.sum(0)
    mono = n_sounding == 1
    poly = dilate(n_sounding >= 2, int(round(GUARD_MS / 1000 / HOP)))
    keep = mono & ~poly
    min_frames = int(round(MIN_SPAN_MS / 1000 / HOP))
    spans, start = [], None
    for i in range(len(keep) + 1):
        on = keep[i] if i < len(keep) else False
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_frames:
                spans.append((start, i))
            start = None
    return spans


def fade(x):
    x = x.astype(np.float32).copy()
    k = min(FADE, len(x) // 2)
    if k > 0:
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        x[:k] *= ramp
        x[-k:] *= ramp[::-1]
    return x


def main():
    for sub in ("audio", "pitch", "examples"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    manifest = open(os.path.join(OUT, "manifest.csv"), "w", newline="")
    mw = csv.writer(manifest)
    mw.writerow(["clip", "source", "span_idx", "start_s", "end_s", "dur_s", "string", "median_hz", "note"])
    audio_list = open(os.path.join(OUT, "audio_list.txt"), "w")

    all_freqs = []                # every kept frame's f0, for the histogram
    low_clips = []                # (median_hz, source, span) for lowest-pitch examples
    tot_clips = tot_dur = 0.0
    n_files = 0

    for jams in sorted(glob.glob(os.path.join(ANNOT_DIR, "*_solo.jams"))):
        stem = os.path.basename(jams)[:-5]
        mic = os.path.join(MIC_DIR, stem + "_mic.wav")
        if not os.path.exists(mic):
            continue
        sr, audio = wavfile.read(mic)
        if audio.ndim > 1:
            audio = audio.mean(1)
        audio = audio.astype(np.float32) / 32768.0
        n, voiced, freq, dur = load_string_grids(jams)
        spans = kept_spans(voiced)
        if not spans:
            continue
        n_files += 1

        chunks, f0_chunks = [], []
        for k, (a, b) in enumerate(spans):
            s0, s1 = int(a * HOP * sr), int(b * HOP * sr)
            seg = audio[s0:s1]
            if len(seg) < 2 * FADE:
                continue
            chunks.append(fade(seg))
            s = int(np.argmax(voiced[:, a:b].sum(1)))     # the one sounding string
            f0 = freq[s, a:b].copy()
            f0_chunks.append(f0)
            med = float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0.0
            all_freqs.append(f0[f0 > 0])
            low_clips.append((med, mic, s0, s1, stem, k))
            tot_clips += 1
            mw.writerow([f"{stem}.wav", stem, k, f"{a*HOP:.3f}", f"{b*HOP:.3f}",
                         f"{(b-a)*HOP:.3f}", s, f"{med:.1f}", note_name(med)])

        if not chunks:
            continue
        concat = np.concatenate(chunks)
        tot_dur += len(concat) / sr
        wavfile.write(os.path.join(OUT, "audio", stem + ".wav"), sr,
                      (np.clip(concat, -1, 1) * 32767).astype(np.int16))
        audio_list.write(f"audio/{stem}.wav\n")
        f0cat = np.concatenate(f0_chunks)
        t = np.arange(len(f0cat)) * HOP
        np.savetxt(os.path.join(OUT, "pitch", stem + ".csv"),
                   np.column_stack([t, f0cat]), delimiter=",", fmt="%.5f")

    manifest.close(); audio_list.close()

    # A/B examples + lowest-pitch focused clips
    for stem in EXAMPLE_FILES:
        src = os.path.join(MIC_DIR, stem + "_mic.wav")
        filt = os.path.join(OUT, "audio", stem + ".wav")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, "examples", stem + "__ORIGINAL.wav"))
        if os.path.exists(filt):
            shutil.copy(filt, os.path.join(OUT, "examples", stem + "__MONOFILTERED.wav"))
    low_clips.sort(key=lambda r: r[0] if r[0] > 0 else 1e9)
    for j, (med, mic, s0, s1, stem, k) in enumerate(low_clips[:6]):
        sr, audio = wavfile.read(mic)
        if audio.ndim > 1:
            audio = audio.mean(1)
        wavfile.write(os.path.join(OUT, "examples",
                      f"lowpitch_{j}_{note_name(med)}_{med:.0f}Hz_{stem}.wav"),
                      sr, audio[s0:s1].astype(np.int16))

    # report
    freqs = np.concatenate(all_freqs)
    print(f"source solo files used: {n_files}")
    print(f"kept clips (spans):     {int(tot_clips)}")
    print(f"total kept audio:       {tot_dur:.1f} s  ({tot_dur/60:.1f} min)")
    print(f"\npitch coverage of kept frames ({len(freqs)} frames):")
    edges = [0, 82, 87, 98, 110, 147, 196, 262, 392, 10000]
    labels = ["<E2", "E2-F2", "F2-G2", "G2-A2", "A2-D3", "D3-G3", "G3-C4", "C4-G4", ">G4"]
    h, _ = np.histogram(freqs, bins=edges)
    for lab, c in zip(labels, h):
        print(f"   {lab:8} {100*c/len(freqs):5.1f}%  {'#'*int(60*c/len(freqs))}")
    lowE_A = 100 * np.mean(freqs < 110)
    print(f"\n   frames below 110 Hz (low E / A region): {lowE_A:.1f}%")
    print(f"   min f0 seen: {freqs.min():.1f} Hz  ({note_name(freqs.min())})")
    print(f"\noutput -> {OUT}")


if __name__ == "__main__":
    main()
