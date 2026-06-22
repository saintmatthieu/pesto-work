On-device PESTO CPU benchmark (Android arm64)
=============================================

What it measures: per-inference time and real-time factor (inference / frame
period) for PESTO, pinned to the phone's little and big cores, at two hops
(11.6 ms = TestApp config, 23 ms = coarse). PACED is the realistic tuner case
(idle between frames -> governor downclocks); b2b is the clocked-up best case.
RT factor < 1 means it keeps real-time on that core.

ONE-TIME PHONE SETUP
  1. Settings > About phone > tap "Build number" 7x to unlock Developer options.
  2. Settings > Developer options > enable "USB debugging".
  3. Plug the phone into this machine via USB; on the phone, accept the
     "Allow USB debugging?" prompt.
  4. Verify it's seen:   ~/Android/Sdk/platform-tools/adb devices
     (should list your device, not "unauthorized").

RUN
     cd /home/matthieu/github/pesto-work/android-bench
     ./run.sh

  It pushes ~63 MB to /data/local/tmp/pestobench, finds the little/big cores by
  max frequency, and runs the 4 cases. Takes ~1 minute.

INTERPRETING
  - Look at the PACED RT factor on the LITTLE core, 11.6 ms hop -- that's the
    worst realistic case. If it's well under 1, PESTO holds real-time even on the
    weakest core. The 23 ms (coarse-hop) column shows the headroom you gain.
  - Reference (this laptop, big core, powersave): b2b RT 0.11, PACED RT ~0.40.

MANUAL FALLBACK (if run.sh's taskset/parsing misbehaves)
     A=~/Android/Sdk/platform-tools/adb
     $A shell mkdir -p /data/local/tmp/pestobench
     for f in pkg/*; do $A push "$f" /data/local/tmp/pestobench/; done
     $A shell chmod 755 /data/local/tmp/pestobench/pestobench
     # run on core 0 (often little) and core 7 (often big); change masks as needed
     $A shell 'cd /data/local/tmp/pestobench && LD_LIBRARY_PATH=. taskset 1  ./pestobench mir-1k_g7_44100_512.onnx 44100 512'
     $A shell 'cd /data/local/tmp/pestobench && LD_LIBRARY_PATH=. taskset 80 ./pestobench mir-1k_g7_44100_512.onnx 44100 512'
  (taskset masks are hex CPU bitmasks: core N = printf %x of (1<<N). If your
   toybox taskset supports it, "taskset -c N" is equivalent and clearer.)

CLEANUP
     ~/Android/Sdk/platform-tools/adb shell rm -rf /data/local/tmp/pestobench
