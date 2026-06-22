#!/usr/bin/env python3
"""Turn raw recordings into voiced, monophonic clips for PESTO self-supervised
fine-tuning. The datamodule does NOT filter silence on its own (no labels), so we
keep only frames that are loud enough AND clearly periodic (single pitch), merge
them into segments, and write each segment as a clip. Builds a CSV the
AudioDataModule can read (paths relative to the CSV's parent dir)."""
import glob, os, sys, wave
import numpy as np

SR_HOP_MS = 10.0
WIN_MS = 40.0
CLARITY_MIN = 0.45
FMIN, FMAX = 60.0, 1000.0
GAP_BRIDGE_MS = 120.0     # merge voiced runs separated by < this
MIN_SEG_MS = 300.0        # drop segments shorter than this
EDGE_TRIM_MS = 30.0       # shave attack transient / release edge

OUT_DIR = "train_clips"
CSV_PATH = "guitar_train.csv"

def load(f):
    w = wave.open(f, "rb"); sr = w.getframerate(); ch = w.getnchannels(); n = w.getnframes()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    return x, sr

def write_wav(path, x, sr):
    x = np.clip(x, -32768, 32767).astype(np.int16)
    w = wave.open(path, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes(x.tobytes()); w.close()

def clarity_f0(seg, sr):
    seg = seg - seg.mean()
    if np.sqrt(np.mean(seg**2)) < 1: return 0.0, 0.0
    seg = seg * np.hanning(len(seg))
    ac = np.correlate(seg, seg, "full")[len(seg)-1:]
    lo, hi = int(sr/FMAX), int(sr/FMIN)
    if hi >= len(ac) or ac[0] <= 0: return 0.0, 0.0
    pk = lo + int(np.argmax(ac[lo:hi]))
    return (ac[pk]/ac[0]), (sr/pk if pk > 0 else 0.0)

def voiced_mask(x, sr):
    W = int(sr*WIN_MS/1000); H = int(sr*SR_HOP_MS/1000)
    rms, clar = [], []
    for s in range(0, len(x)-W, H):
        seg = x[s:s+W]
        r = np.sqrt(np.mean(seg**2)); rms.append(r)
        c, f0 = clarity_f0(seg, sr)
        clar.append(c if (FMIN <= f0 <= FMAX) else 0.0)
    rms = np.array(rms); clar = np.array(clar)
    rms_db = 20*np.log10(rms/32768 + 1e-12)
    floor = np.percentile(rms_db, 10)
    thr = max(floor + 10.0, -58.0)
    return (rms_db > thr) & (clar > CLARITY_MIN), H

def segments_from_mask(mask, H, sr):
    bridge = int(GAP_BRIDGE_MS/SR_HOP_MS)
    idx = np.where(mask)[0]
    if len(idx) == 0: return []
    segs = []; start = idx[0]; prev = idx[0]
    for i in idx[1:]:
        if i - prev <= bridge:
            prev = i
        else:
            segs.append((start, prev)); start = i; prev = i
    segs.append((start, prev))
    # frame idx -> sample idx, with edge trim, min-length filter
    out = []; trim = int(EDGE_TRIM_MS/1000*sr)
    for a, b in segs:
        sa = a*H + trim; sb = b*H + int(WIN_MS/1000*sr) - trim
        if (sb - sa) >= MIN_SEG_MS/1000*sr and sb > sa:
            out.append((sa, sb))
    return out

CHUNK_S = 20.0     # concatenate voiced segments into chunks of this length
MIN_TAIL_S = 2.0   # CQT lowest kernel needs > ~1.5s; drop a shorter remainder
FADE_MS = 5.0      # de-click at each segment edge before concatenation

def fade(seg, sr):
    n = int(FADE_MS/1000*sr)
    if len(seg) > 2*n and n > 0:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        seg = seg.copy(); seg[:n] *= ramp; seg[-n:] *= ramp[::-1]
    return seg

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sys.argv[1:] or sorted(glob.glob("recordings_inbox/schecter*a41_mic*.wav"))
    pool = []; n_segs = 0; sr_ref = None; total_s = 0.0
    for f in files:
        x, sr = load(f); sr_ref = sr
        mask, H = voiced_mask(x, sr)
        segs = segments_from_mask(mask, H, sr)
        fs = 0.0
        for (sa, sb) in segs:
            pool.append(fade(x[sa:sb], sr)); fs += (sb-sa)/sr
        n_segs += len(segs); total_s += fs
        print(f"{os.path.basename(f):55s} {len(segs):3d} segs  {fs:6.1f}s voiced")
    # concatenate all voiced audio, emit fixed-length chunks
    stream = np.concatenate(pool) if pool else np.zeros(0, np.float32)
    chunk = int(CHUNK_S*sr_ref); rows = []
    for i in range(0, len(stream), chunk):
        seg = stream[i:i+chunk]
        if len(seg) < MIN_TAIL_S*sr_ref: break
        name = f"guitar_chunk{len(rows):03d}.wav"
        write_wav(os.path.join(OUT_DIR, name), seg, sr_ref)
        rows.append(f"{OUT_DIR}/{name}")
    with open(CSV_PATH, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"\nTOTAL: {n_segs} voiced segs, {total_s/60:.1f} min -> "
          f"{len(rows)} chunks of {CHUNK_S:.0f}s -> {CSV_PATH}")

if __name__ == "__main__":
    main()
