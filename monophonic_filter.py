"""Find the monophonic spans of GuitarSet *solo* recordings, so we can train a
monophonic model only on frames where exactly one string sounds.

Criterion (frame-accurate): from the 6 per-string `pitch_contour` tracks
(pYIN on each hex channel), a string is "sounding" at a grid instant if it has a
voiced observation there. A frame is KEPT iff exactly one string is sounding.
  n==0  -> silence            (dropped: nothing to learn)
  n==1  -> monophonic         (KEPT)
  n>=2  -> polyphonic overlap (dropped: two played notes at once)

Refinements:
  - guard margin: dilate the polyphonic regions by +/-GUARD_MS so we don't keep
    frames touching an overlap (pitch-tracker lag / energy bleed at note edges).
  - min span: keep only monophonic runs >= MIN_SPAN_MS (each must yield enough
    CQT frames to be worth a training clip).

Note on sympathetic resonance: pYIN tracks the *played* string; a string ringing
sympathetically (below the tracker's confidence) is NOT flagged voiced, so such
frames stay "monophonic" and are KEPT. That is what we want — realistic
monophonic-with-resonance frames, matching the tuner scenario.
"""
import glob
import json
import os

import numpy as np

ANNOT_DIR = "/home/matthieu/Downloads/annotation"
HOP = 256 / 44100.0          # GuitarSet pitch_contour hop (~5.805 ms)
GUARD_MS = 50.0              # exclude this much around any polyphonic region
MIN_SPAN_MS = 120.0          # discard kept runs shorter than this
NUM_STRINGS = 6


def string_voiced_grids(jams_path, hop=HOP):
    """Return (n_frames, voiced[NUM_STRINGS, n_frames] bool, duration)."""
    d = json.load(open(jams_path))
    dur = d["file_metadata"]["duration"]
    n = int(np.ceil(dur / hop)) + 1
    voiced = np.zeros((NUM_STRINGS, n), dtype=bool)
    for a in d["annotations"]:
        if a["namespace"] != "pitch_contour":
            continue
        s = int(a["annotation_metadata"]["data_source"])
        data = a["data"]
        for t, v in zip(data["time"], data["value"]):
            if v.get("voiced") and v.get("frequency", 0) > 0:
                idx = int(round(t / hop))
                if 0 <= idx < n:
                    voiced[s, idx] = True
    return n, voiced, dur


def dilate(mask, k):
    """Binary dilation by k frames each side (mark neighbours True)."""
    if k <= 0:
        return mask
    out = mask.copy()
    for shift in range(1, k + 1):
        out[shift:] |= mask[:-shift]
        out[:-shift] |= mask[shift:]
    return out


def mono_mask(jams_path, guard_ms=GUARD_MS, min_span_ms=MIN_SPAN_MS, hop=HOP):
    n, voiced, dur = string_voiced_grids(jams_path, hop)
    n_sounding = voiced.sum(axis=0)
    mono = n_sounding == 1
    poly = n_sounding >= 2
    poly_guarded = dilate(poly, int(round(guard_ms / 1000.0 / hop)))
    keep = mono & ~poly_guarded
    # split into contiguous runs, drop short ones
    spans, run_start = [], None
    min_frames = int(round(min_span_ms / 1000.0 / hop))
    for i in range(n + 1):
        on = keep[i] if i < n else False
        if on and run_start is None:
            run_start = i
        elif not on and run_start is not None:
            if i - run_start >= min_frames:
                spans.append((run_start * hop, i * hop))
            run_start = None
    return dict(n=n, dur=dur, n_sounding=n_sounding, mono=mono, poly=poly,
                keep=keep, spans=spans)


def timeline(r, cols=88):
    """ASCII overview of one file."""
    n = r["n"]
    edges = np.linspace(0, n, cols + 1).astype(int)
    lines = []
    voiced_any = r["n_sounding"]
    for label, test in [("poly(>=2)", lambda a: (a >= 2).any()),
                        ("mono(==1)", lambda a: (a == 1).any()),
                        ("silence",  lambda a: (a == 0).any())]:
        row = "".join("#" if test(r["n_sounding"][edges[c]:edges[c+1]]) else "." for c in range(cols))
        lines.append(f"  {label:10}|{row}|")
    keep = r["keep"]
    krow = "".join("#" if keep[edges[c]:edges[c+1]].any() else "." for c in range(cols))
    lines.append(f"  {'KEEP':10}|{krow}|")
    return "\n".join(lines)


def main():
    files = sorted(glob.glob(os.path.join(ANNOT_DIR, "*_solo.jams")))
    tot_dur = tot_voiced = tot_mono = tot_poly = tot_kept = 0.0
    n_spans = 0
    span_lengths = []
    for f in files:
        r = mono_mask(f)
        tot_dur += r["dur"]
        tot_voiced += (r["n_sounding"] >= 1).sum() * HOP
        tot_mono += (r["n_sounding"] == 1).sum() * HOP
        tot_poly += (r["n_sounding"] >= 2).sum() * HOP
        kept = sum(e - s for s, e in r["spans"])
        tot_kept += kept
        n_spans += len(r["spans"])
        span_lengths += [e - s for s, e in r["spans"]]

    print(f"solo files: {len(files)}")
    print(f"total audio:         {tot_dur:8.1f} s")
    print(f"  voiced (n>=1):     {tot_voiced:8.1f} s  ({100*tot_voiced/tot_dur:.1f}% of audio)")
    print(f"  monophonic (n==1): {tot_mono:8.1f} s  ({100*tot_mono/tot_voiced:.1f}% of voiced)")
    print(f"  polyphonic (n>=2): {tot_poly:8.1f} s  ({100*tot_poly/tot_voiced:.1f}% of voiced)  <- dropped")
    print(f"after guard {GUARD_MS:.0f}ms + min-span {MIN_SPAN_MS:.0f}ms:")
    print(f"  KEPT:              {tot_kept:8.1f} s  ({100*tot_kept/tot_dur:.1f}% of audio)  in {n_spans} spans")
    sl = np.array(span_lengths)
    print(f"  span length: median {np.median(sl):.2f}s  mean {sl.mean():.2f}s  "
          f"p10 {np.percentile(sl,10):.2f}s  p90 {np.percentile(sl,90):.2f}s")

    ex = os.path.join(ANNOT_DIR, "00_BN1-129-Eb_solo.jams")
    print(f"\nexample timeline — {os.path.basename(ex)} (cols = time):")
    print(timeline(mono_mask(ex)))


if __name__ == "__main__":
    main()
