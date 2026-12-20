"""Per-frame body pose for the speaker (largest person) in a cropped region.

Writes CSV: t, ok, then x,y,vis for nose, shoulders, elbows, wrists, hips, knees, ankles
(normalized to the cropped frame; y grows downward).

Usage: python pose.py <video> <out.csv> <fps> <x0,y0,x1,y1> <scale>
"""
import csv
import os
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pose_landmarker_heavy.task")
J = {"nose": 0, "ls": 11, "rs": 12, "le": 13, "re": 14, "lw": 15, "rw": 16,
     "lh": 23, "rh": 24, "lk": 25, "rk": 26, "la": 27, "ra": 28}


def main(src, dst, fps, crop, scale):
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=2,
        min_pose_detection_confidence=0.4, min_tracking_confidence=0.4))
    cap = cv2.VideoCapture(src)
    vfps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(vfps / fps))
    x0, y0, x1, y1 = crop
    cols = ["t", "ok"] + [f"{k}_{a}" for k in J for a in ("x", "y", "v")]
    with open(dst, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for i in range(0, n, step):
            if i > 0:  # skip to frame i (sequential read is much faster than seeking)
                for _ in range(step - 1):
                    cap.grab()
            ok, fr = cap.read()
            if not ok:
                break
            t = i / vfps
            fr = fr[y0:y1, x0:x1]
            if scale != 1:
                fr = cv2.resize(fr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int(t * 1000))
            if not res.pose_landmarks:
                wr.writerow([f"{t:.2f}", 0] + [""] * (len(cols) - 2))
                continue
            # largest person by shoulder span
            k = max(range(len(res.pose_landmarks)),
                    key=lambda j: abs(res.pose_landmarks[j][11].x - res.pose_landmarks[j][12].x))
            lm = res.pose_landmarks[k]
            row = [f"{t:.2f}", 1]
            for idx in J.values():
                p = lm[idx]
                row += [f"{p.x:.4f}", f"{p.y:.4f}", f"{p.visibility:.2f}"]
            wr.writerow(row)
    cap.release()
    det.close()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]), tuple(map(int, a[4].split(","))), float(a[5]))
