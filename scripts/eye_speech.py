"""Link closed-eye / eyes-off episodes to what was being said.

Usage: python eye_speech.py <eyestats.json> <words.json> <eyes.csv>
"""
import json
import sys

import numpy as np
import pandas as pd


def main(ep_path, words_path, csv_path):
    ep = json.load(open(ep_path))
    r = json.load(open(words_path))
    W = [w for s in r["segments"] for w in s.get("words", [])]
    starts = np.array([w["start"] for w in W])
    ends = np.array([w["end"] for w in W])
    d = pd.read_csv(csv_path)
    d["ear"] = (d.ear_l + d.ear_r) / 2
    usable_t = d[(d.face == 1)].t.to_numpy()

    def speaking(a, b):
        return float(np.clip(np.minimum(ends, b) - np.maximum(starts, a), 0, None).sum() / (b - a))

    # sentence starts = word after one ending in .?!
    sent_starts = [W[i + 1]["start"] for i in range(len(W) - 1) if W[i]["word"].strip().endswith((".", "?", "!"))]
    sent_starts = np.array([W[0]["start"]] + sent_starts)

    rows = []
    for a, b in ep["closed"]:
        near = sent_starts[(sent_starts >= a - 1.5) & (sent_starts <= b)]
        said = " ".join(w["word"].strip() for w in W if w["end"] >= a - 0.5 and w["start"] <= b + 0.5)
        rows.append(dict(t=round(a, 1), dur=round(b - a, 1), speaking=round(speaking(a, b), 2),
                         near_sentence_start=len(near) > 0, said=said))
    df = pd.DataFrame(rows)
    talk_end = W[-1]["end"]
    # density by 5-min block (episodes per on-camera minute)
    blocks = []
    for k in range(0, int(talk_end) + 300, 300):
        cam_min = ((usable_t >= k) & (usable_t < k + 300)).sum() / 5 / 60
        n = ((df.t >= k) & (df.t < k + 300)).sum() if len(df) else 0
        if cam_min > 0.5:
            blocks.append((f"{k // 60}-{k // 60 + 5}m", round(n / cam_min, 1), round(cam_min, 1)))
    print("closed episodes:", len(df))
    if len(df):
        print("share while speaking (>50% of episode has speech):", round((df.speaking > 0.5).mean(), 2))
        print("share within 1.5 s of a sentence start:", round(df.near_sentence_start.mean(), 2))
    print("episodes / on-camera min by 5-min block:", blocks)
    if len(df):
        print(df.sort_values("dur", ascending=False).head(15).to_string(index=False, max_colwidth=110))
    df.to_csv(ep_path.replace(".eyestats.json", ".closed_eps.csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
