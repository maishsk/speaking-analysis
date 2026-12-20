"""Diction proxies from audio + word timestamps (Maish's words only).

- trailing off : loudness of a sentence's last 2 words vs the sentence median (dB)
- emphasis     : SD of loudness across words inside sentences (dB); flat = little stress
- uptalk       : statements whose final word is >2 semitones above the sentence median pitch
- clarity      : Whisper word confidence; runs of >=3 low-confidence words = "unclear stretches"

Usage: [SPEAKERS=...speakers.json] python diction.py <words.json> <media> <out_prefix> [t0] [t1]
"""
import bisect
import json
import os
import subprocess
import sys

import numpy as np
import parselmouth

SR = 16000


def main(jp, media, prefix, t0=0.0, t1=1e9):
    res = json.load(open(jp))
    W = [w for s in res["segments"] for w in s.get("words", []) if t0 <= w["start"] <= t1]
    if os.environ.get("SPEAKERS"):
        segs = json.load(open(os.environ["SPEAKERS"]))["segments"]
        st = [s["start"] for s in segs]
        W = [w for w in W if segs[max(bisect.bisect_right(st, w["start"] + .05) - 1, 0)]["maish"]]
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", media, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    wav = np.frombuffer(raw, dtype=np.float32)
    snd = parselmouth.Sound(wav.astype(np.float64), SR)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=400)
    px, pf = pitch.xs(), pitch.selected_array["frequency"]

    def db(w):
        a, b = int(w["start"] * SR), int(w["end"] * SR)
        seg = wav[a:b]
        return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) > 160 else np.nan

    def f0(w):
        m = (px >= w["start"]) & (px <= w["end"]) & (pf > 0)
        return np.median(pf[m]) if m.sum() >= 3 else np.nan

    for w in W:
        w["db"] = db(w)
        w["f0"] = f0(w)
    # sentences
    sents, cur = [], []
    for w in W:
        cur.append(w)
        if w["word"].strip().endswith((".", "?", "!")):
            sents.append(cur); cur = []
    drops, stress, ups, n_stmt = [], [], 0, 0
    trailing = []
    for s in sents:
        if len(s) < 6:
            continue
        d = np.array([w["db"] for w in s])
        if np.isnan(d).mean() > 0.3:
            continue
        med = np.nanmedian(d)
        drop = np.nanmean(d[-2:]) - med
        drops.append(drop)
        stress.append(np.nanstd(d))
        if drop <= -6:
            trailing.append((round(s[0]["start"], 1), round(float(drop), 1), " ".join(w["word"].strip() for w in s)[-80:]))
        if s[-1]["word"].strip().endswith("."):
            fs = np.array([w["f0"] for w in s])
            if np.isfinite(fs[-1]) and np.isfinite(np.nanmedian(fs)):
                n_stmt += 1
                if 12 * np.log2(fs[-1] / np.nanmedian(fs)) > 2:
                    ups += 1
    probs = np.array([w.get("probability", 1) for w in W])
    low = probs < 0.5
    runs, i = [], 0
    while i < len(W):
        if low[i]:
            j = i
            while j < len(W) and low[j]:
                j += 1
            if j - i >= 3:
                runs.append((round(W[i]["start"], 1), " ".join(w["word"].strip() for w in W[i:j])))
            i = j
        else:
            i += 1
    mins = (W[-1]["end"] - W[0]["start"]) / 60
    out = dict(
        sentences=len(drops),
        final_drop_db_median=round(float(np.median(drops)), 1),
        trailing_off_pct=round(100 * float(np.mean(np.array(drops) <= -6)), 1),
        emphasis_db_sd=round(float(np.median(stress)), 1),
        uptalk_pct=round(100 * ups / max(1, n_stmt), 1),
        word_conf_mean=round(float(probs.mean()), 3),
        low_conf_word_pct=round(100 * float(low.mean()), 1),
        unclear_stretches_per_10min=round(10 * len(runs) / mins, 1),
        unclear_examples=runs[:12],
        trailing_examples=sorted(trailing, key=lambda r: r[1])[:10],
    )
    json.dump(out, open(prefix + ".diction.json", "w"))
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("examples")}))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], float(a[4]) if len(a) > 4 else 0.0, float(a[5]) if len(a) > 5 else 1e9)
