"""MIR-1K RPA through the streaming ONNX path — the exact code path of our C++
PestoPitchDetector wrapper (zero-init cache, one 10 ms chunk per Run, prediction
in MIDI semitones). Validates the guitar-tuner integration on the dataset where
PESTO's published numbers were measured.

Streaming introduces an unknown constant latency vs. the batch (centered-frame)
timeline, so RPA is reported for several candidate time offsets.
"""

import pathlib
import sys

import mir_eval
import numpy as np
import onnxruntime as ort
from scipy.io import wavfile

MIR1K = pathlib.Path("/home/matthieu/github/pesto-work/mir1k/MIR-1K")
MODEL = "/home/matthieu/github/pesto-work/mir1k/mir-1k_g7_16000_160.onnx"
SR = 16000
STEP = 160  # 10 ms
OFFSETS_MS = (0, 10, 20, 30)


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)


def main(limit=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(MODEL, opts)
    cache_size = session.get_inputs()[1].shape[1]

    wavs = sorted((MIR1K / "Wavfile").glob("*.wav"))
    if limit:
        wavs = wavs[:limit]
    rpas = {o: [] for o in OFFSETS_MS}
    weights = []
    for i, wav in enumerate(wavs):
        sr, data = wavfile.read(str(wav))
        assert sr == SR
        voice = (data[:, 1].astype(np.float32) / 32768.0)

        cache = np.zeros((1, cache_size), dtype=np.float32)
        preds = []
        for start in range(0, len(voice) - STEP + 1, STEP):
            chunk = voice[start:start + STEP][None, :]
            p, _c, _v, _a, cache = session.run(
                None, {"audio": chunk, "cache": cache})
            preds.append(float(p.ravel()[-1]))
        est_freq = midi_to_hz(preds)
        est_freq[~np.isfinite(est_freq)] = 0.0

        pv = np.loadtxt(MIR1K / "PitchLabel" / (wav.stem + ".pv"))
        ref_freq = np.where(pv > 0, midi_to_hz(pv), 0.0)
        ref_time = 0.02 * (np.arange(len(pv)) + 1)

        for off in OFFSETS_MS:
            est_time = np.arange(len(est_freq)) * 0.01 - off / 1000.0
            rv, rc, ev, ec = mir_eval.melody.to_cent_voicing(
                ref_time, ref_freq, est_time, est_freq)
            rpas[off].append(mir_eval.melody.raw_pitch_accuracy(rv, rc, ev, ec))
        weights.append(np.sum(ref_freq > 0))

        if (i + 1) % 100 == 0:
            means = {o: f"{100 * np.mean(v):.2f}" for o, v in rpas.items()}
            print(f"  {i + 1}/{len(wavs)}: running mean RPA by offset {means}",
                  flush=True)

    weights = np.array(weights)
    for off in OFFSETS_MS:
        arr = np.array(rpas[off])
        print(f"[onnx-stream g7, offset {off:2d} ms] RPA per-track mean "
              f"{100 * arr.mean():.2f}%  frame-weighted "
              f"{100 * np.average(arr, weights=weights):.2f}%", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
