"""Generate convenient body-emulation listening sets.

For each example, files are named so they sort adjacently:
  bodyrad_NN_<kind>_<note>_<f0>__a_HEX.wav        (input: pickup, strong fundamental)
  bodyrad_NN_<kind>_<note>_<f0>__b_RADIATED.wav   (our emulation: H(f) applied)
  bodyrad_NN_<kind>_<note>_<f0>__c_MIC.wav        (target: real mic) -- solo only

solo notes are monophonic -> the MIC is a clean target to compare against.
comp low-E notes use the per-string hex channel (no clean mic -> HEX/RADIATED only).
All peak-normalised so you compare timbre, not level.
"""
import os, shutil
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve
from body_radiation import rd, estimate_H, make_fir, SR
from materialize_mono_refined import load, note_name, HOP

HEX = "/home/matthieu/Downloads/hex-pickup-samples"
MIC = "/home/matthieu/Downloads/audio_mono-mic"
ANN = "/home/matthieu/Downloads/annotation"
OUT = "/home/matthieu/github/pesto-work/guitarset_solo_mono/examples/body_radiation"
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)

# --- estimate H(f) once, from a clean solo pair ---
hx = rd(f"{HEX}/00_BN1-129-Eb_solo_hex.wav").sum(1)
mc = rd(f"{MIC}/00_BN1-129-Eb_solo_mic.wav")
f, H, C = estimate_H(hx, mc)
fir = make_fir(f, H)


def norm(x):
    return (np.clip(x / (np.abs(x).max() + 1e-9) * 0.95, -1, 1) * 32767).astype(np.int16)


def runs_of(mask, n, minlen):
    mf = int(minlen / HOP); out = []; start = None
    for i in range(n + 1):
        on = mask[i] if i < n else False
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= mf:
                out.append((start, min(i, start + int(1.2 / HOP))))
            start = None
    return out


def solo_notes(stem, want):
    n, voiced, freq, _o, _d = load(f"{ANN}/{stem}.jams")
    items = []
    for a, b in runs_of(voiced.sum(0) == 1, n, 0.45):
        st = int(np.argmax(voiced[:, a:b].sum(1)))
        ff = freq[st, a:b][freq[st, a:b] > 0]
        if len(ff):
            items.append((a, b, st, float(np.median(ff))))
    items.sort(key=lambda r: r[3])
    if len(items) <= want:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, want).astype(int)]


def comp_low(stem, want):
    n, voiced, freq, _o, _d = load(f"{ANN}/{stem}.jams")
    items = []
    for a, b in runs_of(voiced[0], n, 0.45):          # string 0 = low E (per-channel)
        ff = freq[0, a:b][freq[0, a:b] > 0]
        if len(ff):
            items.append((a, b, 0, float(np.median(ff))))
    items.sort(key=lambda r: r[3])
    return items[:want]


def harmonics_db(x, f0, nh=5):
    w = np.hanning(len(x)); X = np.abs(np.fft.rfft(x * w))
    fr = np.fft.rfftfreq(len(x), 1 / SR); amp = 2 * X / w.sum()
    o = [20*np.log10(amp[(fr > k*f0*0.97) & (fr < k*f0*1.03)].max() + 1e-12) for k in range(1, nh+1)]
    return [v - max(o) for v in o]


def emit(idx, kind, stem, st, a, b, f0, with_mic):
    hex6 = rd(f"{HEX}/{stem}_hex.wav")
    s0, s1 = int(a*HOP*SR), int(b*HOP*SR)
    hexc = hex6[s0:s1, st]
    rad = fftconvolve(hexc, fir, mode="same")
    base = f"{OUT}/bodyrad_{idx:02d}_{kind}_{note_name(f0)}_{f0:.0f}Hz"
    wavfile.write(base + "__a_HEX.wav", SR, norm(hexc))
    wavfile.write(base + "__b_RADIATED.wav", SR, norm(rad))
    line = f"  {idx:02d} {kind:9} {note_name(f0):4} {f0:6.1f}Hz"
    if with_mic:
        mc2 = rd(f"{MIC}/{stem}_mic.wav")
        wavfile.write(base + "__c_MIC.wav", SR, norm(mc2[s0:s1]))
        line += "  (HEX/RADIATED/MIC)"
    else:
        line += "  (HEX/RADIATED)"
    if f0 < 200:   # show the harmonic envelope for low notes
        line += f"  H1@hex={harmonics_db(hexc,f0)[0]:.0f}dB -> H1@rad={harmonics_db(rad,f0)[0]:.0f}dB"
    print(line)


print("examples written to", OUT, "\n")
idx = 1
for stem in ["00_BN1-129-Eb_solo", "00_Jazz3-137-Eb_solo", "01_Rock2-85-F_solo"]:
    for (a, b, st, f0) in solo_notes(stem, 2):
        emit(idx, "solo", stem, st, a, b, f0, with_mic=True); idx += 1
for stem in ["00_BN1-129-Eb_comp", "02_BN2-166-Ab_comp"]:
    for (a, b, st, f0) in comp_low(stem, 1):
        emit(idx, "compLowE", stem, st, a, b, f0, with_mic=False); idx += 1
print("\n(H1 should drop a lot if radiation worked; on low notes it barely does"
      " -> the low end is uncalibrated, as found.)")
