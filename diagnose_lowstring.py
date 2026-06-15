"""Localize PESTO's low-string failure WITHOUT any training.

For each guitar open-string pitch we feed three synthetic stimuli through the
streaming ONNX model (the exact path of the C++ wrapper):
  (1) pure sine at f0
  (2) harmonic stack WITH fundamental      (h=1..8, amp 1/h)
  (3) harmonic stack WITHOUT fundamental   (h=2..8) -- mimics a phone mic that
      has rolled off the <100 Hz fundamental of a low plucked string.

Interpretation:
  - if (1)/(2) already fail  -> model cannot represent that pitch (range/training
    limit); only RETRAINING that extends the pitch anchor can fix it.
  - if (1)/(2) succeed but (3) jumps an octave -> pure missing-fundamental
    confusion; training on realistic guitar (which contains exactly this) fixes it.
"""

import numpy as np
import onnxruntime as ort

MODEL = "/home/matthieu/github/saintmatthieu/guitar-tuner2/saint/PitchDetector/Pesto/models/mir-1k_g7_44100_441.onnx"
SR, STEP = 44100, 441
STRINGS = {"E2": 82.41, "A2": 110.0, "D3": 146.83, "G3": 196.0, "B3": 246.94, "E4": 329.63}


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def synth(f0, sr, n, harmonics):
    t = np.arange(n) / sr
    x = np.zeros(n, np.float32)
    for h, amp in harmonics:
        x += amp * np.sin(2 * np.pi * f0 * h * t)
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


def run(session, cache_size, audio):
    cache = np.zeros((1, cache_size), np.float32)
    preds, confs = [], []
    for s in range(0, len(audio) - STEP + 1, STEP):
        p, c, *_rest, cache = session.run(
            None, {"audio": audio[s:s + STEP][None, :], "cache": cache})
        preds.append(float(p.ravel()[-1]))
        confs.append(float(c.ravel()[-1]))
    # skip warm-up, summarize the steady state
    preds, confs = np.array(preds[40:]), np.array(confs[40:])
    return midi_to_hz(np.median(preds)), np.median(confs)


def main():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(MODEL, opts)
    cache_size = session.get_inputs()[1].shape[1]
    n = SR  # 1 second

    full = [(h, 1.0 / h) for h in range(1, 9)]
    nofund = [(h, 1.0 / h) for h in range(2, 9)]

    print(f"{'note':4} {'f0':>7} | {'sine':>22} | {'stack+fund':>22} | {'stack NO fund':>22}")
    for name, f0 in STRINGS.items():
        cells = []
        for harmonics in (None, full, nofund):
            audio = synth(f0, SR, n, [(1, 1.0)]) if harmonics is None \
                else synth(f0, SR, n, harmonics)
            hz, conf = run(session, cache_size, audio)
            cents = 1200 * np.log2(hz / f0)
            tag = "OK" if abs(cents) < 50 else ("OCT" if abs(abs(cents) - 1200) < 100 else "ERR")
            cells.append(f"{hz:7.1f}Hz {cents:+5.0f}c {tag:3} c{conf:.2f}")
        print(f"{name:4} {f0:7.2f} | {cells[0]} | {cells[1]} | {cells[2]}")


if __name__ == "__main__":
    main()
