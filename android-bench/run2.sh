#!/usr/bin/env bash
# CPU-rescue test: can any lever get PESTO under real-time on this phone?
# Tries fp32 vs int8, single-thread (big core) vs 4 threads vs NNAPI offload.
set -euo pipefail
ADB="${ADB:-$HOME/Android/Sdk/platform-tools/adb}"
DIR=/data/local/tmp/pestobench
HERE="$(cd "$(dirname "$0")/pkg" && pwd)"

echo "Device: $($ADB shell getprop ro.product.model | tr -d '\r') / SoC $($ADB shell getprop ro.board.platform | tr -d '\r')"
$ADB shell "mkdir -p $DIR"
for f in pestobench libonnxruntime.so libc++_shared.so \
         mir-1k_g7_44100_512.onnx mir-1k_g7_44100_1024.onnx \
         mir-1k_g7_44100_512.int8.onnx mir-1k_g7_44100_1024.int8.onnx; do
    $ADB push "$HERE/$f" "$DIR/" >/dev/null
done
$ADB shell "chmod 755 $DIR/pestobench"

freqs="$($ADB shell 'for c in /sys/devices/system/cpu/cpu[0-9]*; do n=${c##*cpu}; f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null||echo 0); echo "$n $f"; done' | tr -d '\r')"
big=$(echo "$freqs" | sort -k2 -n | tail -1 | awk '{print $1}')
bigmask=$(printf '%x' $(( 1 << big )))
echo "big core = cpu$big (mask $bigmask).  Frame budgets: 512->11.6ms, 1024->23.2ms."

bench() {  # $1=modelfile $2=chunk $3=threads $4=ep $5=taskset(optional hexmask)
    local ts=""; [ -n "${5:-}" ] && ts="taskset $5"
    $ADB shell "cd $DIR && LD_LIBRARY_PATH=. $ts ./pestobench $1 44100 $2 $3 $4" | tr -d '\r'
}

for m in 512 1024; do
    echo; echo "===== ${m}-sample hop ($([ $m = 512 ] && echo 11.6 || echo 23.2) ms) ====="
    echo "-- fp32 --"
    bench mir-1k_g7_44100_$m.onnx      $m 1 cpu   "$bigmask"   # 1 thread, big core
    bench mir-1k_g7_44100_$m.onnx      $m 4 cpu   ""           # 4 threads, scheduler's choice
    bench mir-1k_g7_44100_$m.onnx      $m 1 nnapi ""           # NNAPI offload
    echo "-- int8 --"
    bench mir-1k_g7_44100_$m.int8.onnx $m 1 cpu   "$bigmask"
    bench mir-1k_g7_44100_$m.int8.onnx $m 4 cpu   ""
    bench mir-1k_g7_44100_$m.int8.onnx $m 1 nnapi ""
done
echo; echo "RT factor < 1 on a realistic config (esp. PACED) = PESTO can hold real-time."
