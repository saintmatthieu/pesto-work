"""Forensic spectrum analysis of guitar_1/e2.wav to test WHY the fundamental
is weak: microphone/chain high-pass (my claim) vs source-side (pluck/body).

Key test: a high-pass that suppresses 82 Hz must suppress 57 Hz even MORE.
So compare the 57 Hz background drone level to the 82 Hz fundamental level,
and look at the low-frequency response shape.
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import get_window

PATH = "/home/matthieu/github/saintmatthieu/guitar-tuner2/eval/testFiles/notes/guitar_1/e2.wav"
F0 = 82.41  # E2
START = 0.6755

sr, x = wavfile.read(PATH)
if x.ndim > 1:
    x = x.mean(1)
x = x.astype(np.float64) / 32768.0


def spec(seg):
    w = get_window("hann", len(seg))
    X = np.fft.rfft(seg * w)
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    amp = 2 * np.abs(X) / np.sum(w)          # amplitude re full-scale sine
    db = 20 * np.log10(amp + 1e-12)
    return f, db


def db_at(f, db, target, halfwidth=2.0):
    band = (f > target - halfwidth) & (f < target + halfwidth)
    return db[band].max() if band.any() else float("nan")


bg = x[: int((START - 0.05) * sr)]                       # ~0.6 s background
note = x[int((START + 0.15) * sr): int((START + 1.15) * sr)]  # 1 s of note (past attack)

fb, db_b = spec(bg)
fn, db_n = spec(note)

print(f"file dur {len(x)/sr:.2f}s, bg {len(bg)/sr:.2f}s, note window 1.00s\n")

print("== background: strongest peaks below 150 Hz ==")
low = fb < 150
idx = np.argsort(db_b[low])[::-1]
flow = fb[low]; dlow = db_b[low]
seen = []
for i in idx:
    fhz = flow[i]
    if any(abs(fhz - s) < 3 for s in seen):
        continue
    seen.append(fhz)
    print(f"   {fhz:6.1f} Hz : {dlow[i]:6.1f} dBFS")
    if len(seen) >= 5:
        break

print("\n== levels during the NOTE window (dBFS) ==")
for label, fr in [("drone ~57Hz", 57), ("mains 50Hz", 50), ("60Hz", 60),
                  ("FUNDAMENTAL 82Hz", F0), ("H2 165", 2*F0), ("H3 247", 3*F0),
                  ("H4 330", 4*F0), ("H5 412", 5*F0)]:
    print(f"   {label:18}: {db_at(fn, db_n, fr):6.1f}")

print("\n== the decisive comparison ==")
d57 = db_at(fn, db_n, 57)
d82 = db_at(fn, db_n, F0)
print(f"   57 Hz drone:      {d57:6.1f} dBFS")
print(f"   82 Hz fundamental:{d82:6.1f} dBFS")
print(f"   difference:       {d82 - d57:+.1f} dB  (fundamental minus drone)")
print("   -> a high-pass that weakened 82 Hz would weaken 57 Hz MORE; if 57 Hz")
print("      is at or above 82 Hz, the chain is NOT high-passing the fundamental.")

print("\n== harmonic envelope of the note (re strongest harmonic) ==")
hs = [db_at(fn, db_n, k*F0) for k in range(1, 11)]
ref = max(hs)
for k, d in enumerate(hs, 1):
    bar = "#" * int(max(0, (d - ref + 60)) / 2)
    print(f"   H{k:<2} {k*F0:6.1f}Hz : {d-ref:6.1f} dB  {bar}")

print("\n== low-frequency response shape (background, 1/3-oct-ish, dBFS) ==")
for lo, hi in [(25,40),(40,63),(63,100),(100,160),(160,250),(250,400)]:
    band = (fb >= lo) & (fb < hi)
    rms = 10*np.log10(np.mean((10**(db_b[band]/10))) + 1e-12) if band.any() else float("nan")
    print(f"   {lo:4d}-{hi:4d} Hz : {rms:6.1f}")
