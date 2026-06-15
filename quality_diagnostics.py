"""Quantify the data-quality concerns on the GuitarSet solo set:
 (1) vibrato, (2) glissando/slide-ins, (3) note-edge / next-note-attack bleed,
 (4) very short notes — and simulate a refined filter (edge-erode + min interior).
Also confirms whether vibrato/glissando are in the metadata at all.
"""
import glob, json, os
import numpy as np
from monophonic_filter import HOP, GUARD_MS, MIN_SPAN_MS, dilate, NUM_STRINGS

ANN = "/home/matthieu/Downloads/annotation"


def load(jams):
    d = json.load(open(jams))
    dur = d["file_metadata"]["duration"]
    n = int(np.ceil(dur / HOP)) + 1
    voiced = np.zeros((NUM_STRINGS, n), bool)
    freq = np.full((NUM_STRINGS, n), np.nan, np.float32)
    notes = []                       # (string, onset_s, dur_s, midi)
    ns = set()
    for a in d["annotations"]:
        ns.add(a["namespace"])
        if a["namespace"] == "pitch_contour":
            s = int(a["annotation_metadata"]["data_source"])
            for t, v in zip(a["data"]["time"], a["data"]["value"]):
                if v.get("voiced") and v.get("frequency", 0) > 0:
                    i = int(round(t / HOP))
                    if 0 <= i < n:
                        voiced[s, i] = True
                        freq[s, i] = v["frequency"]
        elif a["namespace"] == "note_midi":
            s = int(a["annotation_metadata"]["data_source"])
            for o in a["data"]:
                notes.append((s, o["time"], o["duration"], o["value"]))
    return n, voiced, freq, notes, dur, ns


def cents(f, ref):
    return 1200 * np.log2(f / ref)


def main():
    files = sorted(glob.glob(os.path.join(ANN, "*_solo.jams")))
    all_ns = set()
    durs = []
    vib_notes = vib_total = 0
    gliss_notes = 0
    note_total = 0
    # refined-filter accounting
    base_keep = erode_keep = 0.0

    erode_ms, min_interior_ms = 70.0, 150.0
    er = int(round(erode_ms / 1000 / HOP))
    mi = int(round(min_interior_ms / 1000 / HOP))

    edge_frames = interior_frames = 0
    EDGE = int(round(60 / 1000 / HOP))

    for f in files:
        n, voiced, freq, notes, dur, ns = load(f)
        all_ns |= ns

        # --- base monophonic keep mask (current filter) ---
        nsound = voiced.sum(0)
        keep = (nsound == 1) & ~dilate(nsound >= 2, int(round(GUARD_MS/1000/HOP)))
        base_keep += keep.sum() * HOP

        # edge vs interior of kept runs
        i = 0
        while i < len(keep):
            if keep[i]:
                j = i
                while j < len(keep) and keep[j]:
                    j += 1
                L = j - i
                e = min(EDGE, L // 2)
                edge_frames += 2 * e
                interior_frames += max(0, L - 2 * e)
                i = j
            else:
                i += 1

        # --- refined: erode each kept run, require interior >= min ---
        ek = keep.copy()
        # erosion = AND with shifted versions
        for sft in range(1, er + 1):
            ek[:-sft] &= keep[sft:]
            ek[sft:] &= keep[:-sft]
        # drop runs shorter than mi
        i = 0
        while i < len(ek):
            if ek[i]:
                j = i
                while j < len(ek) and ek[j]:
                    j += 1
                if j - i >= mi:
                    erode_keep += (j - i) * HOP
                i = j
            else:
                i += 1

        # --- per-note vibrato / glissando / duration ---
        for (s, t0, d0, midi) in notes:
            note_total += 1
            durs.append(d0)
            a, b = int(round(t0/HOP)), int(round((t0+d0)/HOP))
            fc = freq[s, a:b]
            fc = fc[~np.isnan(fc)]
            if len(fc) < 6:
                continue
            ref = np.median(fc)
            c = cents(fc, ref)
            # vibrato: oscillation in the sustain (drop first/last ~60ms)
            k = min(EDGE, len(c)//3)
            sust = c[k:len(c)-k] if len(c) > 2*k else c
            if len(sust) > 4 and (np.percentile(sust, 90) - np.percentile(sust, 10)) > 40:
                vib_notes += 1
                vib_total += (b - a) * HOP
            # glissando: monotonic-ish big change over first ~80ms
            head = c[:min(EDGE+4, len(c))]
            if len(head) > 3 and abs(head[-1] - head[0]) > 80:
                gliss_notes += 1

    durs = np.array(durs)
    print("metadata namespaces present:", sorted(all_ns))
    print("  -> no 'technique'/'vibrato'/'bend' namespace: vibrato & glissando are NOT labelled,")
    print("     but both are derivable from pitch_contour (shown below).\n")

    print(f"NOTE DURATIONS (note_midi, {note_total} solo notes):")
    print(f"  median {np.median(durs)*1000:.0f} ms | p10 {np.percentile(durs,10)*1000:.0f} ms | "
          f"<150ms: {100*np.mean(durs<0.15):.0f}% | <100ms: {100*np.mean(durs<0.10):.0f}%\n")

    print(f"VIBRATO: {100*vib_notes/note_total:.0f}% of notes (>40 cents p10-p90 in sustain), "
          f"~{vib_total/60:.1f} min of audio")
    print(f"GLISSANDO/slide-in: {100*gliss_notes/note_total:.0f}% of notes (>80 cents over first ~80ms)\n")

    print(f"EDGE vs INTERIOR of current kept spans (±60ms edge):")
    tot = edge_frames + interior_frames
    print(f"  edge frames: {100*edge_frames/tot:.0f}%   interior: {100*interior_frames/tot:.0f}%")
    print("  (edge frames carry attacks, slide-ins and next-note bleed)\n")

    print(f"YIELD: current filter {base_keep/60:.1f} min  ->  "
          f"refined (erode {erode_ms:.0f}ms + min interior {min_interior_ms:.0f}ms) "
          f"{erode_keep/60:.1f} min")


if __name__ == "__main__":
    main()
