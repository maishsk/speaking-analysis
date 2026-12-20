"""Delivery metrics from a word-timestamped Whisper transcript (+ pitch from audio).

Usage: python speech.py <words.json> <media> <out_prefix> [start_s] [end_s]
start/end trim the window to the talk itself (drop intros/outros/Q&A by host).
"""
import bisect
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np
import parselmouth

FILLERS = {"um", "uh", "erm", "uhm", "hmm", "mm",
           "אה", "אהה", "אההה", "אממ", "אמממ", "הממ", "מממ"}
PHRASES_BY_LANG = {
    "en": ["you know", "i mean", "kind of", "sort of", "basically", "actually", "right?",
           "okay", "ok", "i think", "just", "really", "so,", "like,"],
    "he": ["כאילו", "בעצם", "סוג של", "פשוט", "יעני", "נגיד", "אוקיי", "נכון?", "אז,"],
}
SO_START = {"en": r"^(so|and so|okay,? so)\b", "he": r"^(אז|ואז|אוקיי,? אז)\b"}


def phrase_re(p):
    """Regex for a phrase. Trailing punctuation ("so,", "right?") must be there literally;
    a phrase ending in a letter needs a word boundary ("ok" must not match "okay")."""
    return r"\b" + re.escape(p) + (r"\b" if p[-1].isalnum() else "")


def norm(w):
    return re.sub(r"[^\w'?]", "", w.lower())


def main(jp, media, prefix, t0=0.0, t1=1e9):
    res = json.load(open(jp))
    lang = res.get("language", "en") if res.get("language") in PHRASES_BY_LANG else "en"
    PHRASES = PHRASES_BY_LANG[lang]
    allw = [w for s in res["segments"] for w in s.get("words", [])
            if t0 <= w["start"] <= t1]
    # Optional speaker filter (SPEAKERS=<prefix>.speakers.json from diarize.py):
    # keep only Maish's words, split into runs wherever someone else spoke.
    runs = [allw]
    if os.environ.get("SPEAKERS"):
        segs = json.load(open(os.environ["SPEAKERS"]))["segments"]
        starts = [s["start"] for s in segs]
        def is_me(w):
            i = bisect.bisect_right(starts, w["start"] + 0.05) - 1
            return segs[max(i, 0)]["maish"]
        runs, cur = [], []
        for w in allw:
            if is_me(w):
                cur.append(w)
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
    words = [w for r in runs for w in r]
    text = " ".join(w["word"].strip() for w in words)
    low = text.lower()
    dur = sum(r[-1]["end"] - r[0]["start"] for r in runs)
    # pauses between consecutive words (within a run)
    gaps = [(r[i]["end"], r[i + 1]["start"] - r[i]["end"], r[i]["word"].strip())
            for r in runs for i in range(len(r) - 1)]
    long_gaps = [g for g in gaps if g[1] >= 0.5]
    sent_end = lambda w: w.endswith((".", "?", "!"))
    mid_pauses = [g for g in long_gaps if not sent_end(g[2]) and not g[2].endswith(",")]
    speaking = dur - sum(g[1] for g in gaps if g[1] >= 0.25)
    toks = [norm(w["word"]) for w in words]
    fill = [(w["start"], norm(w["word"])) for w in words if norm(w["word"]) in FILLERS]
    # sentence-initial "so"
    sents = re.split(r"(?<=[.?!])\s+", text)
    so_start = sum(1 for s in sents if re.match(SO_START[lang], s.lower()))
    phrase_counts = {p: len(re.findall(phrase_re(p), low)) for p in PHRASES}
    # immediate word repetitions ("the the", "I- I")
    reps = sum(1 for a, b in zip(toks, toks[1:]) if a and a == b and a not in {"very", "no", "yes"})
    # per-minute WPM
    mins = int(dur // 60) + 1
    per_min = Counter(int((w["start"] - words[0]["start"]) // 60) for w in words)
    wpm_series = [per_min.get(i, 0) for i in range(mins)]
    # pitch variation
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(words[0]["start"]),
                        "-to", str(words[-1]["end"]), "-i", media, "-ac", "1", "-ar", "16000", tmp.name],
                       check=True)
        snd = parselmouth.Sound(tmp.name)
    pitch = snd.to_pitch(time_step=0.02, pitch_floor=60, pitch_ceiling=400)
    xs, fs = pitch.xs(), pitch.selected_array["frequency"].copy()
    # silence pitch outside Maish's runs (other speakers)
    t_base = words[0]["start"]
    keep = np.zeros_like(xs, dtype=bool)
    for r in runs:
        keep |= (xs >= r[0]["start"] - t_base) & (xs <= r[-1]["end"] - t_base)
    fs[~keep] = 0
    f0 = fs[fs > 0]
    st = 12 * np.log2(f0 / np.median(f0))
    # windowed (10 s) pitch SD to find flat stretches
    win_sd = []
    for a in np.arange(0, xs[-1], 10):
        m = (xs >= a) & (xs < a + 10) & (fs > 0)
        if m.sum() > 50:
            win_sd.append(float(np.std(12 * np.log2(fs[m] / np.median(f0)))))
    out = dict(
        lang=lang,
        window=[round(words[0]["start"], 1), round(words[-1]["end"], 1)],
        minutes=round(dur / 60, 1), words=len(words),
        wpm_overall=round(len(words) / (dur / 60)), wpm_articulation=round(len(words) / (speaking / 60)),
        wpm_by_minute=wpm_series,
        pauses_ge_0_5s_per_min=round(len(long_gaps) / (dur / 60), 1),
        pauses_ge_1s=sum(1 for g in gaps if g[1] >= 1), pauses_ge_2s=sum(1 for g in gaps if g[1] >= 2),
        mid_sentence_pause_share=round(len(mid_pauses) / max(1, len(long_gaps)), 2),
        fillers_total=len(fill), fillers_per_min=round(len(fill) / (dur / 60), 2),
        filler_breakdown=dict(Counter(f for _, f in fill)),
        so_sentence_starts=so_start, sentences=len(sents),
        phrase_counts={k: v for k, v in phrase_counts.items() if v},
        repetitions=reps,
        pitch_sd_semitones=round(float(np.std(st)), 2),
        pitch_flat_windows_pct=round(100 * float(np.mean(np.array(win_sd) < 2.0)), 1) if win_sd else None,
        filler_times=[round(t, 1) for t, _ in fill],
    )
    json.dump(out, open(prefix + ".speech.json", "w"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("wpm_by_minute", "filler_times")}, ensure_ascii=False))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], float(a[4]) if len(a) > 4 else 0.0, float(a[5]) if len(a) > 5 else 1e9)
