"""Label each Whisper segment as Maish or someone else, by voice.

Reference voice = a solo recording of the speaker (default: Maish's Build Stuff
2024 talk, 60-900 s). Each Whisper segment >= 1 s is embedded (Resemblyzer) and
scored against the reference; the top/bottom 20% seed in-recording "me" / "other"
voice profiles, which are refined for a few rounds, then lightly smoothed.
Writes <prefix>.speakers.json with per-segment labels.

Usage: [REF_VOICE=<media>[,start_s,end_s]] python diarize.py <words.json> <media> <out_prefix>
"""
import json
import os
import subprocess
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from resemblyzer import VoiceEncoder  # noqa: E402

SR = 16000
_ref = os.environ.get("REF_VOICE", "media/qhBA3geHki8.mp4,60,900").split(",")
REF = (_ref[0], float(_ref[1]), float(_ref[2])) if len(_ref) == 3 else (_ref[0],)


def load(path, a=None, b=None):
    cmd = ["ffmpeg", "-loglevel", "error"]
    if a is not None:
        cmd += ["-ss", str(a), "-to", str(b)]
    cmd += ["-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)


def main(words_path, media, prefix):
    enc = VoiceEncoder("cpu", verbose=False)
    ref = enc.embed_utterance(load(*REF))
    wav = load(media)
    segs = json.load(open(words_path))["segments"]
    rows, embs = [], []
    for s in segs:
        a, b = int(s["start"] * SR), int(s["end"] * SR)
        if s["end"] - s["start"] < 1.0:
            continue
        e = enc.embed_utterance(wav[a:b])
        embs.append(e)
        rows.append(dict(start=round(s["start"], 2), end=round(s["end"], 2), sim=float(e @ ref)))
    if len(embs) < 5:
        sys.exit(f"diarize: only {len(embs)} segments >= 1 s, too few to tell voices apart")
    X = np.array(embs)
    sims = np.array([r["sim"] for r in rows])
    # Seed in-recording voice profiles from the most/least Maish-like segments,
    # then classify by nearest profile (removes room/mic bias of the global reference).
    hi, lo = np.percentile(sims, 80), np.percentile(sims, 20)
    c_me = X[sims >= hi].mean(0); c_me /= np.linalg.norm(c_me)
    c_ot = X[sims <= lo].mean(0); c_ot /= np.linalg.norm(c_ot)
    for _ in range(5):
        lab = (X @ c_me) > (X @ c_ot)
        if lab.all() or (~lab).all():
            break
        c_me = X[lab].mean(0); c_me /= np.linalg.norm(c_me)
        c_ot = X[~lab].mean(0); c_ot /= np.linalg.norm(c_ot)
    # smooth: a segment flips only if both neighbours disagree with it
    lab = lab.copy()
    for i in range(1, len(lab) - 1):
        if lab[i - 1] == lab[i + 1] != lab[i]:
            lab[i] = lab[i - 1]
    means = [float(sims[lab].mean()) if lab.any() else -1, float(sims[~lab].mean()) if (~lab).any() else -1]
    # solo talk: the "other" group still sounds like Maish (cross-check on DEV403: James 0.60, Maish 0.73)
    solo = bool(means[1] > 0.66 or means[1] < 0)
    for r, l in zip(rows, lab):
        r["maish"] = bool(solo or l)
    tot = sum(r["end"] - r["start"] for r in rows)
    mine = sum(r["end"] - r["start"] for r in rows if r["maish"])
    out = dict(cluster_sims=[round(float(m), 3) for m in means], solo=solo,
               maish_share=round(mine / tot, 3), segments=rows)
    json.dump(out, open(prefix + ".speakers.json", "w"))
    print(json.dumps({k: v for k, v in out.items() if k != "segments"}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
