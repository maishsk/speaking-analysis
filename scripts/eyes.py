"""Per-frame eye/face metrics for a talk video.

Samples the video at FPS frames/sec, runs MediaPipe Face Landmarker on each
sampled frame, keeps the largest face, and writes one CSV row per frame:
  t, face (0/1), face_w (fraction of frame width), cx, cy,
  blink_l, blink_r, squint_l, squint_r, look_down, look_up,
  ear_l, ear_r (geometric eye aspect ratio), yaw, pitch, roll (degrees)

Usage: python eyes.py <video.mp4> <out.csv> [fps] [x0,y0,x1,y1] [scale]
(face_w is then a fraction of the cropped, scaled width)
"""
import csv
import math
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "face_landmarker.task")

# Landmark indices for eye aspect ratio (MediaPipe 468 mesh)
L_EYE = dict(h=(33, 133), v=[(160, 144), (158, 153)])
R_EYE = dict(h=(362, 263), v=[(385, 380), (387, 373)])


def ear(lm, eye, w, h):
    p = lambda i: np.array([lm[i].x * w, lm[i].y * h])
    horiz = np.linalg.norm(p(eye["h"][0]) - p(eye["h"][1]))
    vert = np.mean([np.linalg.norm(p(a) - p(b)) for a, b in eye["v"]])
    return vert / horiz if horiz > 0 else float("nan")


def euler(mat):
    m = np.array(mat)[:3, :3]
    sy = math.sqrt(m[0, 0] ** 2 + m[1, 0] ** 2)
    pitch = math.degrees(math.atan2(m[2, 1], m[2, 2]))
    yaw = math.degrees(math.atan2(-m[2, 0], sy))
    roll = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    return yaw, pitch, roll


def main(src, dst, fps=5.0, crop=None, scale=1.0):
    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=3,
        min_face_detection_confidence=0.4,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    det = vision.FaceLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(src)
    vfps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(vfps / fps))
    cols = ["t", "face", "face_w", "cx", "cy", "blink_l", "blink_r", "squint_l", "squint_r",
            "look_down", "look_up", "ear_l", "ear_r", "yaw", "pitch", "roll"]
    with open(dst, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for i in range(0, n, step):
            if step > 30:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            elif i > 0:
                # sequential read is much faster than seeking; skip to frame i
                for _ in range(step - 1):
                    cap.grab()
            ok, frame = cap.read()  # this is frame i, so t below matches the image
            if not ok:
                break
            t = i / vfps
            if crop:
                x0, y0, x1, y1 = crop
                frame = frame[y0:y1, x0:x1]
                if scale != 1.0:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = det.detect_for_video(img, int(t * 1000))
            if not res.face_landmarks:
                wr.writerow([f"{t:.2f}", 0] + [""] * (len(cols) - 2))
                continue
            # largest face
            def width(lms):
                xs = [p.x for p in lms]
                return max(xs) - min(xs)
            k = max(range(len(res.face_landmarks)), key=lambda j: width(res.face_landmarks[j]))
            lm = res.face_landmarks[k]
            bs = {c.category_name: c.score for c in res.face_blendshapes[k]}
            yaw, pitch, roll = euler(res.facial_transformation_matrixes[k])
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            wr.writerow([
                f"{t:.2f}", 1, f"{width(lm):.4f}", f"{np.mean(xs):.3f}", f"{np.mean(ys):.3f}",
                f"{bs['eyeBlinkLeft']:.3f}", f"{bs['eyeBlinkRight']:.3f}",
                f"{bs['eyeSquintLeft']:.3f}", f"{bs['eyeSquintRight']:.3f}",
                f"{(bs['eyeLookDownLeft'] + bs['eyeLookDownRight']) / 2:.3f}",
                f"{(bs['eyeLookUpLeft'] + bs['eyeLookUpRight']) / 2:.3f}",
                f"{ear(lm, L_EYE, w, h):.4f}", f"{ear(lm, R_EYE, w, h):.4f}",
                f"{yaw:.1f}", f"{pitch:.1f}", f"{roll:.1f}",
            ])
    cap.release()
    det.close()


if __name__ == "__main__":
    a = sys.argv
    crop = tuple(map(int, a[4].split(","))) if len(a) > 4 else None
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 5.0, crop, float(a[5]) if len(a) > 5 else 1.0)
