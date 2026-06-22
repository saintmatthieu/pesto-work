# PESTO CPU benchmark — iOS

Same experiment as the Android `android-bench/`, for an iPhone: per-inference time
and real-time factor (inference / frame period) for PESTO via ONNX Runtime, at the
11.6 ms and 50 ms hops, single-thread and 4-thread. **RT factor < 1 = holds real-time.**

Needs a Mac with Xcode + a physical iPhone (a few minutes of setup). I couldn't test
this end-to-end (no Mac here), so treat it as a near-complete starting point — any
API mismatch in your ONNX Runtime version is a one-line fix.

## Files here
- `PestoBenchApp.swift` — the whole app (UI + benchmark).
- `mir-1k_g7_44100_512.onnx`  (11.6 ms hop) and `mir-1k_g7_44100_2205.onnx` (50 ms hop).

## Setup (≈5 min)
1. Xcode → new **iOS App**, SwiftUI, name it e.g. `PestoBench`.
2. Add ONNX Runtime. Easiest is Swift Package Manager:
   File → Add Package Dependencies → `https://github.com/microsoft/onnxruntime-swift-package-manager`
   → add the **onnxruntime** (or `onnxruntime-objc`) product to the app target.
   (CocoaPods alternative: `pod 'onnxruntime-objc'`.)
3. Replace the generated `ContentView.swift` / `App.swift` with `PestoBenchApp.swift`
   (delete the auto-generated `@main` App struct so there's only one).
4. Drag both `.onnx` files into the project; tick **Copy items if needed** and
   **add to the app target** (so they're in the app bundle).
5. Select your iPhone as the run target (**not** a simulator), set your signing team,
   Build & Run.

## Running
Tap **Run benchmark**. Results appear on screen and in the Xcode console. Ideally:
- run it a few times (first run warms caches / thermals),
- keep the phone cool and the app in the foreground.

## Reading it
- The decisive line is **`mir-1k_g7_44100_512 t=1 ... PACED RT`** (worst hop, single
  thread) and the 50 ms model. For reference, on a budget Android (Galaxy A41 / Helio
  P65) the 50 ms model was RT 0.55 single-thread on a big core, 0.20 on 4 threads.
- iPhones use Apple A-series cores (much faster than that A41), so expect comfortably
  sub-1 RT — this run confirms the upper end of the device range.

## Notes / limitations
- iOS has **no core pinning** (no `taskset`), so we report single- vs 4-thread; the OS
  picks the cores. That's fine — the question is just "does it hold real-time."
- Uses the **CPU** execution provider, matching the Android CPU test (apples-to-apples).
  ORT also has a CoreML EP, but on Android the analogous NNAPI offload was *slower*, so
  CPU is the fair and likely-best comparison.
- The simulator runs on the Mac's CPU and is meaningless — use a real device.
