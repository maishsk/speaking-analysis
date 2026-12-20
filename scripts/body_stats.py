"""Body-language metrics from pose.py output. Distances are in shoulder-widths (SW),
so they don't depend on zoom. Hand to face = a wrist within 0.6 SW of the nose for >= 1 s.
Camera pans make absolute position meaningless, so
movement is measured from the legs (feet moving relative to each other / to hips).

Usage: [SPEAKERS=...] python body_stats.py <pose.csv> <out_prefix> [t0] [t1]
"""
import bisect
import json
import os
import sys

import numpy as np
import pandas as pd

FPS = 5
MIN_FACE_S = 1.0  # a hand-to-face moment must last at least this long


def sustained(mask, seconds):
    """Keep only runs of True frames that last >= seconds; also return the run count.
    A single False frame inside a run (landmark jitter) does not break it."""
    m = mask.fillna(False).astype(bool).to_numpy().copy()
    m[1:-1] |= m[:-2] & m[2:]
    out, n_runs, need, i = np.zeros(len(m), dtype=bool), 0, int(round(seconds * FPS)), 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            if j - i >= need:
                out[i:j] = True
                n_runs += 1
            i = j
        else:
            i += 1
    return pd.Series(out, index=mask.index), n_runs


def main(csvp, prefix, t0=0.0, t1=1e9):
    d = pd.read_csv(csvp)
    d = d[(d.t >= t0) & (d.t <= t1)].copy()
    d["me"] = True
    if os.environ.get("SPEAKERS"):
        segs = json.load(open(os.environ["SPEAKERS"]))["segments"]
        st = [s["start"] for s in segs]
        d["me"] = d.t.map(lambda t: segs[max(bisect.bisect_right(st, t) - 1, 0)]["maish"] and t >= segs[0]["start"])
    ok = (d.ok == 1) & (d.ls_v > 0.5) & (d.rs_v > 0.5) & d.me
    d.loc[~ok, d.columns[2:-1]] = np.nan
    sw = np.hypot(d.ls_x - d.rs_x, d.ls_y - d.rs_y)
    sw_med = np.nanmedian(sw)
    d["sw"] = sw
    cx, cy = (d.ls_x + d.rs_x) / 2, (d.ls_y + d.rs_y) / 2
    hip_y = np.where((d.lh_v > 0.5) & (d.rh_v > 0.5), (d.lh_y + d.rh_y) / 2, cy + 1.6 * sw)  # torso ~1.6 SW
    vis_l, vis_r = d.lw_v > 0.5, d.rw_v > 0.5
    n = ok.sum()
    pct = lambda m: round(100 * float((m & ok).sum()) / max(1, n), 1)

    # hand states
    up_l = vis_l & (d.lw_y < hip_y - 0.1 * sw)
    up_r = vis_r & (d.rw_y < hip_y - 0.1 * sw)
    gesture_zone = up_l | up_r
    hanging = (~up_l) & (~up_r) & (vis_l | vis_r)
    together = vis_l & vis_r & (np.hypot(d.lw_x - d.rw_x, d.lw_y - d.rw_y) < 0.45 * sw)
    nose_ok = d.nose_v > 0.5
    face_l = vis_l & nose_ok & (np.hypot(d.lw_x - d.nose_x, d.lw_y - d.nose_y) < 0.6 * sw)
    face_r = vis_r & nose_ok & (np.hypot(d.rw_x - d.nose_x, d.rw_y - d.nose_y) < 0.6 * sw)
    hand_face, face_events = sustained(face_l | face_r, MIN_FACE_S)
    crossed = vis_l & vis_r & (np.hypot(d.lw_x - d.re_x, d.lw_y - d.re_y) < 0.5 * sw) & \
        (np.hypot(d.rw_x - d.le_x, d.rw_y - d.le_y) < 0.5 * sw)
    hidden = (d.lw_v < 0.3) & (d.rw_v < 0.3)

    # gesture motion: wrist speed relative to shoulder centre, in SW/s
    def speed(wx, wy):
        rx, ry = (wx - cx) / sw, (wy - cy) / sw
        return np.hypot(rx.diff(), ry.diff()) * FPS

    sl = speed(d.lw_x, d.lw_y).where(vis_l)
    sr = speed(d.rw_x, d.rw_y).where(vis_r)
    sp = pd.concat([sl, sr], axis=1).max(axis=1).rolling(3, center=True, min_periods=1).median()
    moving = sp > 0.6
    both = (sl.rolling(3, center=True, min_periods=1).median() > 0.6) & (sr.rolling(3, center=True, min_periods=1).median() > 0.6)
    # gesture strokes = rising edges of "moving"
    strokes = int(((moving.astype(int).diff() == 1) & ok).sum())
    # gesture width: how far wrists go sideways from the body, while gesturing
    ext = pd.concat([((d.lw_x - cx).abs() / sw).where(up_l), ((d.rw_x - cx).abs() / sw).where(up_r)], axis=1).max(axis=1)
    wide = ext > 1.0  # beyond ~ the shoulder line by half a shoulder

    # facing: shoulder span shrinks when turned sideways
    turned = sw < 0.65 * sw_med

    mins = n / FPS / 60

    # legs / stance (only if feet are visible often enough)
    feet = (d.la_v > 0.5) & (d.ra_v > 0.5) & ok
    leg = {}
    if feet.mean() > 0.25:
        stance = (np.hypot(d.la_x - d.ra_x, d.la_y - d.ra_y) / sw).where(feet)
        rel = ((d.la_x - d.ra_x) / sw).where(feet)
        step_sp = rel.diff().abs() * FPS
        stepping = (step_sp.rolling(5, center=True, min_periods=2).max() > 0.8) & feet
        hipc = ((d.lh_x + d.rh_x) / 2 - (d.la_x + d.ra_x) / 2) / sw
        still = feet & ~stepping
        sway_sd = float(hipc.where(still).rolling(25, min_periods=10).std().median())
        bouts = int((stepping.astype(int).diff() == 1).sum())
        mins_feet = feet.sum() / FPS / 60
        leg = dict(feet_visible_pct=round(100 * float(feet.sum()) / max(1, n), 1),
                   stance_width_sw=round(float(stance.where(still).median()), 2),
                   stepping_pct=round(100 * float(stepping.sum()) / max(1, feet.sum()), 1),
                   step_bouts_per_min=round(bouts / max(mins_feet, 0.1), 1),
                   sway_sd_sw=round(sway_sd, 3))
    out = dict(
        measured_min=round(mins, 1),
        gesture_zone_pct=pct(gesture_zone), hands_hanging_pct=pct(hanging),
        hands_together_pct=pct(together), hand_to_face_pct=pct(hand_face),
        hand_to_face_events=face_events, hand_to_face_per_10min=round(10 * face_events / max(mins, 0.1), 1),
        arms_crossed_pct=pct(crossed), hands_hidden_pct=pct(hidden),
        hands_moving_pct=pct(moving), two_handed_pct=pct(both),
        gesture_strokes_per_min=round(strokes / max(mins, 0.1), 1),
        wide_gesture_pct_of_raised=round(100 * float(wide.sum()) / max(1, float(gesture_zone.sum())), 1),
        turned_away_pct=pct(turned),
        **leg,
    )
    # moments for verification
    def moments(mask, k=6):
        ts = d.t[mask & ok].to_numpy()
        if len(ts) == 0:
            return []
        groups = np.split(ts, np.where(np.diff(ts) > 1.0)[0] + 1)
        groups.sort(key=len, reverse=True)
        return [round(float(g[len(g) // 2]), 1) for g in groups[:k]]
    out["moments"] = dict(together=moments(together), face=moments(hand_face), hanging=moments(hanging),
                          turned=moments(turned), wide=moments(wide & gesture_zone), crossed=moments(crossed))
    json.dump(out, open(prefix + ".body.json", "w"))
    print(json.dumps({k: v for k, v in out.items() if k != "moments"}))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 0.0, float(a[4]) if len(a) > 4 else 1e9)
