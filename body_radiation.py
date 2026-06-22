"""Emulate the guitar body's radiation filter: turn hex-pickup audio (string
motion, strong fundamental) into mic-like radiated audio (weak fundamental).

Proper transfer-function estimate (not a magnitude ratio):
    H(f) = Pxy(f) / Pxx(f),   x = hex (input), y = mic (output)
weighted by coherence Cxy (ignore frequencies without a clean shared signal).
Estimated from SOLO (monophonic -> mic and hex see the same single note, clean).
"""
import json, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import welch, csd, coherence, firwin2, fftconvolve

MIC = "/home/matthieu/Downloads/audio_mono-mic"
HEX = "/home/matthieu/Downloads/hex-pickup-samples"
ANN = "/home/matthieu/Downloads/annotation"
OUT = "/home/matthieu/github/pesto-work/guitarset_solo_mono/examples/body_radiation"
SR = 44100
os.makedirs(OUT, exist_ok=True)
NPERSEG = 8192


def rd(p):
    sr, x = wavfile.read(p)
    return x.astype(np.float64) / 32768.0


def smooth_log(f, h, frac=1/12):
    out = h.copy()
    for i, fi in enumerate(f):
        if fi <= 0:
            continue
        m = (f >= fi * 2 ** -frac) & (f <= fi * 2 ** frac)
        out[i] = h[m].mean()
    return out


def estimate_H(hx, mc):
    n = min(len(hx), len(mc)); hx, mc = hx[:n], mc[:n]
    f, Pxx = welch(hx, SR, nperseg=NPERSEG)
    _, Pxy = csd(hx, mc, SR, nperseg=NPERSEG)
    _, Cxy = coherence(hx, mc, SR, nperseg=NPERSEG)
    H = np.abs(Pxy) / (Pxx + 1e-12)
    good = Cxy > 0.5
    if good.sum() > 10:                       # use only trustworthy bins
        H = np.interp(f, f[good], H[good])
    H = smooth_log(f, H)
    mid = (f >= 200) & (f <= 1000)
    H = H / np.median(H[mid])
    return f, H, Cxy


def make_fir(f, H, ntaps=2049):
    fn = np.concatenate([[0.0], f / (SR / 2), [1.0]])
    g = np.concatenate([[H[0]], H, [H[-1]]])
    fn, idx = np.unique(fn, return_index=True)
    return firwin2(ntaps, fn, g[idx])


def harmonics_db(x, f0, nh=6):
    w = np.hanning(len(x)); X = np.abs(np.fft.rfft(x * w))
    fr = np.fft.rfftfreq(len(x), 1 / SR); amp = 2 * X / w.sum()
    out = [20*np.log10(amp[(fr > k*f0*0.97) & (fr < k*f0*1.03)].max() + 1e-12)
           for k in range(1, nh + 1)]
    ref = max(out)
    return [o - ref for o in out]


def low_e_segment(comp_stem):
    d = json.load(open(os.path.join(ANN, comp_stem + ".jams")))
    pc = [a for a in d["annotations"] if a["namespace"] == "pitch_contour"
          and a["annotation_metadata"]["data_source"] == "0"][0]
    tv = [(t, v["frequency"]) for t, v in zip(pc["data"]["time"], pc["data"]["value"])
          if v.get("voiced") and v.get("frequency", 0) > 0]
    times = [t for t, _ in tv]; freqs = [fr for _, fr in tv]
    best = cur = [0]
    for i in range(1, len(times)):
        if times[i] - times[i-1] < 0.03:
            cur = cur + [i]
        else:
            best = cur if len(cur) > len(best) else best; cur = [i]
    best = cur if len(cur) > len(best) else best
    return times[best[0]], times[best[-1]], float(np.median([freqs[i] for i in best]))


def main():
    solo, comp = "00_BN1-129-Eb_solo", "00_BN1-129-Eb_comp"
    hx = rd(os.path.join(HEX, solo + "_hex.wav")).sum(1)
    mc = rd(os.path.join(MIC, solo + "_mic.wav"))
    f, H, C = estimate_H(hx, mc)

    print("=== H(f) [dB re ~330Hz] and coherence (estimated from SOLO) ===")
    print(f"   {'freq':>6} {'H(dB)':>7} {'coher':>6}  (low coherence => estimate untrustworthy)")
    for hz in [50, 82, 110, 147, 196, 247, 330, 494, 660, 1000]:
        i = np.argmin(np.abs(f - hz))
        print(f"   {hz:5d}Hz {20*np.log10(H[i]+1e-12):+6.1f} {C[i]:6.2f}")

    # how much usable low-frequency signal is there to estimate from?
    print(f"\n   coherence>0.5 below 130 Hz: {np.mean(C[(f>40)&(f<130)]>0.5)*100:.0f}% of bins"
          f"  (solos rarely play low -> little to learn the low-end transfer from)")

    fir = make_fir(f, H)
    t0, t1, f0 = low_e_segment(comp)
    lowE = rd(os.path.join(HEX, comp + "_hex.wav"))[int(t0*SR):int(t1*SR), 0]
    synthE = fftconvolve(lowE, fir, mode="same")
    print(f"\n=== apply H to isolated low-E ({f0:.0f}Hz): harmonic envelope (dB re strongest) ===")
    raw, syn = harmonics_db(lowE, f0), harmonics_db(synthE, f0)
    print(f"   {'harm':5}{'hexRaw':>8}{'radiated':>9}   target: real mic low-E has H1 ~ -30 dB")
    for k in range(5):
        print(f"   H{k+1:<4}{raw[k]:7.1f}{syn[k]:8.1f}")

    nrm = lambda x: (np.clip(x/(np.abs(x).max()+1e-9)*.95, -1, 1)*32767).astype(np.int16)
    wavfile.write(os.path.join(OUT, f"lowE_{f0:.0f}Hz_HEX_raw.wav"), SR, nrm(lowE))
    wavfile.write(os.path.join(OUT, f"lowE_{f0:.0f}Hz_RADIATION_emulated.wav"), SR, nrm(synthE))
    print(f"\naudio -> {OUT}")


if __name__ == "__main__":
    main()
