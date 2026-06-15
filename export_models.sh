#!/usr/bin/env bash
# Exports the PESTO streaming ONNX models needed by guitar-tuner2:
# - one per corpus sample rate for the benchmark (step = 10 ms = sampleRate/100)
# - one matching the TestApp's framing (44.1 kHz, block size 512)
set -euo pipefail
cd "$(dirname "$0")/pesto"
PY=../venv/bin/python
MODELS=/home/matthieu/github/saintmatthieu/guitar-tuner2/saint/PitchDetector/Pesto/models
PYTHONPATH=. $PY -m realtime.export_onnx mir-1k_g7 -r 44100 -c 441 -b 1 \
    -s "$MODELS/mir-1k_g7_44100_441.onnx"
PYTHONPATH=. $PY -m realtime.export_onnx mir-1k_g7 -r 48000 -c 480 -b 1 \
    -s "$MODELS/mir-1k_g7_48000_480.onnx"
PYTHONPATH=. $PY -m realtime.export_onnx mir-1k_g7 -r 44100 -c 512 -b 1 \
    -s "$MODELS/mir-1k_g7_44100_512.onnx"
echo "Exported models:"
ls -la "$MODELS"
