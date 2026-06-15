"""Same MIR-1K RPA evaluation as eval_mir1k.py, but against pesto-pitch 1.0.0
(the paper-era release) and its v1 "mir-1k" checkpoint — the exact model behind
the published 96.1% (Table 1 of the ISMIR 2023 paper).
Run with venv1 (pesto-pitch==1.0.0), NOT the repo clone.
"""

import pathlib
import sys

import mir_eval
import numpy as np
import torch
from scipy.io import wavfile

from pesto import load_model

MIR1K = pathlib.Path("/home/matthieu/github/pesto-work/mir1k/MIR-1K")
STEP_MS = 10.0
SR = 16000


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)


@torch.inference_mode()
def evaluate(checkpoint, limit=None):
    model = load_model(checkpoint, step_size=STEP_MS)
    model.eval()

    wavs = sorted((MIR1K / "Wavfile").glob("*.wav"))
    if limit:
        wavs = wavs[:limit]
    rpas, weights = [], []
    for i, wav in enumerate(wavs):
        sr, data = wavfile.read(str(wav))
        assert sr == SR, f"{wav}: unexpected sample rate {sr}"
        # right channel = vocals; left = accompaniment
        voice = torch.from_numpy(data[:, 1].astype(np.float32) / 32768.0)

        f0, conf = model(voice, sr=sr, convert_to_freq=True, return_activations=False)
        est_freq = f0.squeeze().numpy().astype(np.float64)
        est_time = np.arange(len(est_freq)) * (STEP_MS / 1000.0)

        pv = np.loadtxt(MIR1K / "PitchLabel" / (wav.stem + ".pv"))
        ref_freq = np.where(pv > 0, midi_to_hz(pv), 0.0)
        ref_time = 0.02 * (np.arange(len(pv)) + 1)  # first frame centered at 20 ms

        rv, rc, ev, ec = mir_eval.melody.to_cent_voicing(
            ref_time, ref_freq, est_time, est_freq)
        rpa = mir_eval.melody.raw_pitch_accuracy(rv, rc, ev, ec)
        rpas.append(rpa)
        weights.append(rv.sum())

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(wavs)}: running mean RPA {np.mean(rpas):.4f}",
                  flush=True)

    rpas, weights = np.array(rpas), np.array(weights)
    print(f"[v1 {checkpoint}] tracks: {len(rpas)}")
    print(f"[v1 {checkpoint}] RPA (per-track mean):    {100 * rpas.mean():.2f}%")
    print(f"[v1 {checkpoint}] RPA (frame-weighted):    "
          f"{100 * np.average(rpas, weights=weights):.2f}%", flush=True)


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    evaluate("mir-1k", limit)
