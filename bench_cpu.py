"""Measure PESTO ONNX inference time per frame and the real-time factor.

real-time factor = inference_time / frame_period.  <1 means it keeps up when the
core is clocked; >1 means it cannot sustain real-time on that core.

Portable: needs only `pip install onnxruntime numpy` and a .onnx model. Run it on
any device (laptop, Apple-Silicon Mac, Android via Termux) to get that device's
number. Pin to one core to emulate a phone little core, e.g.:
    taskset -c 0 python bench_cpu.py           # Linux: pin to core 0
"""
import sys, time
import numpy as np
import onnxruntime as ort

MODELS = "/home/matthieu/github/saintmatthieu/guitar-tuner2/saint/PitchDetector/Pesto/models"
# (model file, sample_rate, chunk) -> frame period = chunk/sr
CONFIGS = [
    (f"{MODELS}/mir-1k_g7_44100_512.onnx", 44100, 512),   # TestApp config
    (f"{MODELS}/mir-1k_g7_44100_441.onnx", 44100, 441),   # benchmark, 10 ms hop
]
N_WARMUP, N_RUNS = 50, 2000


def bench(path, sr, chunk):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    cache = np.zeros((1, s.get_inputs()[1].shape[1]), np.float32)
    audio = (0.1 * np.random.randn(1, chunk)).astype(np.float32)
    frame_ms = 1000.0 * chunk / sr

    def run():
        nonlocal cache
        *_, cache = s.run(None, {"audio": audio, "cache": cache})

    for _ in range(N_WARMUP):
        run()

    # (1) back-to-back: core stays clocked -> best case
    bt = np.empty(N_RUNS)
    for i in range(N_RUNS):
        t = time.perf_counter(); run(); bt[i] = (time.perf_counter() - t) * 1000.0

    # (2) paced: idle one frame between inferences so the governor can downclock,
    #     as in a real tuner (an audio callback every frame, mostly idle).
    npaced = int(5.0 / (chunk / sr))
    pc = np.empty(npaced)
    for i in range(npaced):
        t = time.perf_counter(); run(); dt = time.perf_counter() - t
        pc[i] = dt * 1000.0
        rem = (chunk / sr) - dt
        if rem > 0:
            time.sleep(rem)

    print(f"{path.split('/')[-1]:26} frame={frame_ms:5.1f}ms | "
          f"back-to-back {np.median(bt):5.2f}ms (RT {np.median(bt)/frame_ms:.2f}) | "
          f"PACED {np.median(pc):5.2f}ms (RT {np.median(pc)/frame_ms:.2f})")


def main():
    print(f"onnxruntime {ort.__version__}, single-thread CPU")
    try:
        gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
        print(f"cpu0 governor: {gov}")
    except OSError:
        pass
    print()
    for path, sr, chunk in CONFIGS:
        bench(path, sr, chunk)
    print("\nRT factor <1 = keeps real-time on this core; >1 = cannot.")


if __name__ == "__main__":
    main()
