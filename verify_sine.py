"""Sanity-check the exported PESTO ONNX models on known sine tones.

Verifies input/output names+shapes by introspection and confirms the
`prediction` units (expected: MIDI semitones, A4 = 69).
Uses only numpy + onnxruntime; does not import pesto code.
"""

import sys

import numpy as np
import onnxruntime as ort

MODELS = "/home/matthieu/github/saintmatthieu/guitar-tuner2/saint/PitchDetector/Test/models"
TONES_HZ = [110.0, 220.0, 440.0]  # A2, A3, A4


def midi_to_hz(midi):
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def check(model_path, sample_rate, step):
    print(f"\n=== {model_path} ===")
    session = ort.InferenceSession(model_path)
    for i in session.get_inputs():
        print(f"  input  {i.name}: {i.shape} {i.type}")
    for o in session.get_outputs():
        print(f"  output {o.name}: {o.shape} {o.type}")

    cache_size = session.get_inputs()[1].shape[1]
    ok = True
    for f0 in TONES_HZ:
        cache = np.zeros((1, cache_size), dtype=np.float32)
        n = np.arange(step, dtype=np.float32)
        results = []
        for chunk_idx in range(100):  # 1 second
            t = (chunk_idx * step + n) / sample_rate
            audio = (0.5 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)[None, :]
            pred, conf, *_rest, cache = session.run(None, {"audio": audio, "cache": cache})
            results.append((float(pred.ravel()[-1]), float(conf.ravel()[-1])))
        # Skip the first half (model warm-up), average the rest.
        tail = results[50:]
        midi = np.mean([r[0] for r in tail])
        conf = np.mean([r[1] for r in tail])
        hz = midi_to_hz(midi)
        err_cents = 1200 * np.log2(hz / f0)
        status = "OK" if abs(err_cents) < 50 else "MISMATCH"
        if status != "OK":
            ok = False
        print(
            f"  {f0:7.1f} Hz sine -> prediction {midi:7.3f} (as MIDI -> {hz:8.2f} Hz, "
            f"{err_cents:+7.1f} cents), confidence {conf:.3f}  [{status}]"
        )
    return ok


def main():
    ok = True
    ok &= check(f"{MODELS}/mir-1k_g7_44100_441.onnx", 44100, 441)
    ok &= check(f"{MODELS}/mir-1k_g7_48000_480.onnx", 48000, 480)
    print("\nAll checks passed" if ok else "\nUNIT MISMATCH — prediction may not be MIDI")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
