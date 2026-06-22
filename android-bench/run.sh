#!/usr/bin/env bash
# On-device PESTO CPU benchmark. Pushes the arm64 binary + ORT + models to the
# phone and runs them pinned to the little and big cores, at 11.6 ms and 23 ms hops.
#
# Prereqs: phone connected via USB, USB debugging ON (Settings > Developer options),
# and you've accepted the RSA fingerprint prompt on the phone.
set -euo pipefail

ADB="${ADB:-$HOME/Android/Sdk/platform-tools/adb}"
DIR=/data/local/tmp/pestobench
HERE="$(cd "$(dirname "$0")/pkg" && pwd)"

echo "Device: $($ADB shell getprop ro.product.model | tr -d '\r') / SoC $($ADB shell getprop ro.board.platform | tr -d '\r')"
$ADB shell "mkdir -p $DIR"
for f in pestobench libonnxruntime.so libc++_shared.so \
         mir-1k_g7_44100_512.onnx mir-1k_g7_44100_1024.onnx; do
    $ADB push "$HERE/$f" "$DIR/" >/dev/null
done
$ADB shell "chmod 755 $DIR/pestobench"

# --- discover little vs big cores by max frequency ---
echo; echo "Per-core max frequency (kHz):"
freqs="$($ADB shell 'for c in /sys/devices/system/cpu/cpu[0-9]*; do n=${c##*cpu}; f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo 0); echo "$n $f"; done' | tr -d '\r')"
echo "$freqs" | awk '{printf "  cpu%s  %s\n",$1,$2}'
little=$(echo "$freqs" | sort -k2 -n | head -1 | awk '{print $1}')
big=$(echo "$freqs"   | sort -k2 -n | tail -1 | awk '{print $1}')
echo "little=cpu$little  big=cpu$big"

run_on() {  # $1 = core index
    local core="$1" mask
    mask=$(printf '%x' $(( 1 << core )))
    for m in 512 1024; do
        $ADB shell "cd $DIR && LD_LIBRARY_PATH=. taskset $mask ./pestobench mir-1k_g7_44100_$m.onnx 44100 $m" | tr -d '\r'
    done
}

echo; echo "=== LITTLE core (cpu$little) ==="; run_on "$little"
echo; echo "=== BIG core (cpu$big) ===";        run_on "$big"
echo; echo "RT factor <1 => keeps real-time on that core. PACED is the realistic"
echo "tuner case (idle between frames); b2b is the clocked-up best case."
