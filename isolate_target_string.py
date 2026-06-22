"""For each target low string, concatenate the moments where ONLY that string is
voiced (all other strings silent per the labels), from its hex channel. This is
the cleanest possible single-string audio: no other string is being played, so
there is no active bleed source. For auditioning bleed + sufficiency.

Raw hex channel (strong fundamental) -- this is the bleed check, not the radiation
step. Run over whatever hex files are present locally.
"""
import glob, json, os
import numpy as np
from scipy.io import wavfile
from materialize_mono_refined import HOP, NUM_STRINGS

HEX = "/home/matthieu/Downloads/hex-pickup-samples"
ANN = "/home/matthieu/Downloads/annotation"
OUT = "/home/matthieu/github/pesto-work/guitarset_solo_mono/examples/target_isolated"
SR = 44100
FADE = int(0.005 * SR)
MINLEN = 0.10                       # min run length to keep (auditionable)
TARGETS = {0: "lowE", 1: "A"}
os.makedirs(OUT, exist_ok=True)


def grids(stem):
    d = json.load(open(f"{ANN}/{stem}.jams"))
    n = int(np.ceil(d["file_metadata"]["duration"] / HOP)) + 1
    voiced = np.zeros((NUM_STRINGS, n), bool)
    for a in d["annotations"]:
        if a["namespace"] != "pitch_contour":
            continue
        s = int(a["annotation_metadata"]["data_source"])
        for t, v in zip(a["data"]["time"], a["data"]["value"]):
            if v.get("voiced") and v.get("frequency", 0) > 0:
                i = int(round(t / HOP))
                if 0 <= i < n:
                    voiced[s, i] = True
    return n, voiced


def fade(x):
    x = x.astype(np.float32).copy()
    k = min(FADE, len(x) // 2)
    if k:
        r = np.linspace(0, 1, k, dtype=np.float32)
        x[:k] *= r; x[-k:] *= r[::-1]
    return x


def runs(mask, n, mf):
    out, st = [], None
    for i in range(n + 1):
        on = mask[i] if i < n else False
        if on and st is None:
            st = i
        elif not on and st is not None:
            if i - st >= mf:
                out.append((st, i))
            st = None
    return out


def main():
    hex_files = sorted(glob.glob(f"{HEX}/*_hex.wav"))
    mf = int(MINLEN / HOP)
    print(f"hex files available locally: {len(hex_files)} (full GuitarSet set = 360)\n")
    for t, name in TARGETS.items():
        chunks = []
        per_file = []
        for hf in hex_files:
            stem = os.path.basename(hf)[:-8]            # strip _hex.wav
            if not os.path.exists(f"{ANN}/{stem}.jams"):
                continue
            sr, hex6 = wavfile.read(hf)
            hex6 = hex6.astype(np.float32) / 32768.0
            n, voiced = grids(stem)
            n = min(n, hex6.shape[0] // 1)
            others = np.delete(voiced, t, axis=0).sum(0)
            mask = voiced[t] & (others == 0)
            secs = 0.0
            for a, b in runs(mask, len(mask), mf):
                s0, s1 = int(a*HOP*sr), int(b*HOP*sr)
                seg = hex6[s0:s1, t]
                if len(seg) >= 2*FADE:
                    chunks.append(fade(seg)); secs += len(seg)/sr
            if secs > 0:
                per_file.append((stem, secs))
        total = sum(c.shape[0] for c in chunks) / SR if chunks else 0.0
        if chunks:
            cat = np.concatenate(chunks)
            wavfile.write(f"{OUT}/{name}_only.wav", SR,
                          (np.clip(cat, -1, 1)*32767).astype(np.int16))
        print(f"=== {name} (string {t}): {total:.1f} s isolated, {len(chunks)} segments ===")
        for stem, s in sorted(per_file, key=lambda r: -r[1]):
            print(f"     {s:5.1f} s  {stem}")
        if total > 0:
            print(f"   -> {name}_only.wav   (rough scale to full 360-file set: ~{total*360/len(hex_files)/60:.0f} min)")
        print()
    print(f"audio -> {OUT}")


if __name__ == "__main__":
    main()
