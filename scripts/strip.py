"""Labelled face crops from several videos in one image.

Usage: python strip.py <out.jpg> <cols> <spec> [<spec> ...]
spec = vid|t|crop|label   (crop = "x0,y0,x1,y1,scale" or "-" for full frame)
"""
import sys

import cv2
import numpy as np
import pandas as pd

W = 300


def tile(vid, t, crop, label):
    csv = f"out/{vid}.crop.eyes.csv" if crop != "-" else f"out/{vid}.eyes.csv"
    d = pd.read_csv(csv)
    d = d[d.face == 1]
    row = d.iloc[(d.t - t).abs().argmin()]
    cap = cv2.VideoCapture(f"media/{vid}.mp4")
    cap.set(cv2.CAP_PROP_POS_MSEC, row.t * 1000)
    ok, fr = cap.read()
    if crop != "-":
        x0, y0, x1, y1, sc = crop.split(",")
        fr = fr[int(y0):int(y1), int(x0):int(x1)]
        fr = cv2.resize(fr, None, fx=float(sc), fy=float(sc), interpolation=cv2.INTER_CUBIC)
    h, w = fr.shape[:2]
    fw = row.face_w * w * 1.6
    cx, cy = row.cx * w, row.cy * h
    c = fr[int(max(0, cy - fw * 0.55)):int(min(h, cy + fw * 0.45)), int(max(0, cx - fw / 2)):int(min(w, cx + fw / 2))]
    c = cv2.resize(c, (W, W), interpolation=cv2.INTER_CUBIC)
    c = cv2.copyMakeBorder(c, 0, 26, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(c, label, (5, W + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
    return c


def main(out, cols, specs):
    tiles = [tile(v, float(t), c, l) for v, t, c, l in (s.split("|") for s in specs)]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
