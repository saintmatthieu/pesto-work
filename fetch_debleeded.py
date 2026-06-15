import os
import numpy as np
from scipy.io import wavfile
from remotezip import RemoteZip

URL = "https://zenodo.org/records/3371780/files/audio_hex-pickup_debleeded.zip?download=1"
OUT = os.path.expanduser("~/Downloads/hex-pickup-debleeded-samples")
os.makedirs(OUT, exist_ok=True)

STRINGS = ["1_lowE", "2_A", "3_D", "4_G", "5_B", "6_highE"]


def split(stem, suffix):
    sr, data = wavfile.read(os.path.join(OUT, stem + suffix))
    d = os.path.join(OUT, stem + "_per-string")
    os.makedirs(d, exist_ok=True)
    for ch, name in enumerate(STRINGS):
        wavfile.write(os.path.join(d, f"{name}.wav"), sr, data[:, ch])
    mix = data.astype(np.float64).sum(axis=1)
    mix = (mix / np.abs(mix).max() * 0.98 * 32767).astype(np.int16)
    wavfile.write(os.path.join(OUT, stem + "_pickup-mix.wav"), sr, mix)


with RemoteZip(URL) as z:
    names = [n for n in z.namelist() if n.lower().endswith(".wav")]
    print("total wav entries:", len(names))
    print("example names:", names[:3])
    # match the same excerpts we pulled from the original set
    stems = ["00_BN1-129-Eb_solo", "00_BN1-129-Eb_comp",
             "00_Jazz3-137-Eb_solo", "01_Rock2-85-F_solo"]
    for stem in stems:
        match = [n for n in names if os.path.basename(n).startswith(stem)]
        if not match:
            print("MISSING", stem)
            continue
        member = match[0]
        suffix = os.path.basename(member)[len(stem):]   # e.g. _hex_cln.wav
        z.extract(member, OUT)
        # flatten if extracted into a subdir
        src = os.path.join(OUT, member)
        dst = os.path.join(OUT, os.path.basename(member))
        if src != dst:
            os.replace(src, dst)
        import wave
        w = wave.open(dst)
        print(f"{os.path.basename(member)}: {w.getnchannels()}ch {w.getframerate()}Hz "
              f"{round(w.getnframes()/w.getframerate(),1)}s {round(os.path.getsize(dst)/1e6,1)}MB")
        if stem.startswith("00_BN1-129-Eb"):
            split(stem, suffix)

print("done ->", OUT)
