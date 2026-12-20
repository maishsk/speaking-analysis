"""Turn per-frame eye metrics into episodes and summary stats.

Thresholds are relative to the talk's own open-eye baseline (90th percentile
EAR on usable frames), calibrated by hand on the Build Stuff 2024 webcam talk:
  closed  : EAR < 0.40 * baseline   (~0.15 there)
  lowered : EAR < 0.70 * baseline   (~0.27 there) - lids down / eyes downcast
A normal blink is < ~0.4 s, so only runs >= MIN_RUN seconds count as episodes.

Usage: python eye_stats.py <eyes.csv> <video_width_px> <out_prefix>
"""
import bisect
import json
import os
import sys

import numpy as np
import pandas as pd

FPS = 5
MIN_FACE_PX = 70
MAX_YAW = 30
MIN_RUN = 0.6       # closed episode
MIN_RUN_LOW = 1.0   # "not on audience" episode


def runs(mask, t):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            out.append((t[start], t[end] + 1 / FPS))
            start = None
    return out


def main(csvp, width, prefix):
    d = pd.read_csv(csvp)
    d["ear"] = (d.ear_l + d.ear_r) / 2
    d["usable"] = (d.face == 1) & (d.face_w * width >= MIN_FACE_PX) & (d.yaw.abs() <= MAX_YAW)
    if os.environ.get("SPEAKERS"):  # only count frames while Maish is the one talking
        segs = json.load(open(os.environ["SPEAKERS"]))["segments"]
        starts = [x["start"] for x in segs]
        me = lambda t: segs[max(bisect.bisect_right(starts, t) - 1, 0)]["maish"] and t >= segs[0]["start"]
        d["usable"] &= d.t.map(me)
    d.loc[~d.usable, "ear"] = np.nan
    # 3-frame median smooth to kill single-frame landmark jitter (NaN-aware)
    d["ear_s"] = d.ear.rolling(3, center=True, min_periods=2).median()
    u = d[d.usable & d.ear_s.notna()]
    if u.empty:
        stats = dict(frames=len(d), usable_frames=0, measurable=False,
                     reason=f"no frames with a face >= {MIN_FACE_PX}px wide and |yaw| <= {MAX_YAW} deg")
        json.dump(dict(stats=stats, closed=[], low=[]), open(prefix + ".eyestats.json", "w"))
        print(json.dumps(stats))
        return
    base = float(u.ear_s.quantile(0.9))
    closed = (d.ear_s < 0.40 * base) & d.usable
    low = (d.ear_s < 0.70 * base) & d.usable
    t = d.t.to_numpy()
    ep_closed = [r for r in runs(closed.to_numpy(), t) if r[1] - r[0] >= MIN_RUN]
    ep_low = [r for r in runs(low.to_numpy(), t) if r[1] - r[0] >= MIN_RUN_LOW]
    on_cam_s = len(u) / FPS
    stats = dict(
        frames=len(d), usable_frames=int(len(u)), on_camera_min=round(on_cam_s / 60, 1),
        usable_pct=round(100 * len(u) / len(d), 1), baseline_ear=round(base, 3),
        pct_closed_frames=round(100 * closed.sum() / len(u), 1),
        pct_low_frames=round(100 * low.sum() / len(u), 1),
        closed_episodes=len(ep_closed),
        closed_eps_per_min=round(len(ep_closed) / (on_cam_s / 60), 2),
        closed_ep_time_pct=round(100 * sum(b - a for a, b in ep_closed) / on_cam_s, 1),
        longest_closed_s=round(max([b - a for a, b in ep_closed], default=0), 1),
        low_episodes=len(ep_low),
        low_ep_time_pct=round(100 * sum(b - a for a, b in ep_low) / on_cam_s, 1),
        longest_low_s=round(max([b - a for a, b in ep_low], default=0), 1),
        median_pitch=round(float(u.pitch.median()), 1),
        median_yaw=round(float(u.yaw.median()), 1),
    )
    json.dump(dict(stats=stats, closed=ep_closed, low=ep_low), open(prefix + ".eyestats.json", "w"))
    print(json.dumps(stats))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
