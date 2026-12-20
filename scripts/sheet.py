"""Contact sheet of face crops at given timestamps, labelled with metrics.

Usage: python sheet.py <video> <eyes.csv> <out.jpg> t1 t2 ...   (or "full t" for a full frame)
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd


def crop(frame, row, pad=1.6):
    h, w = frame.shape[:2]
    fw = row.face_w * w * pad
    cx, cy = row.cx * w, row.cy * h
    x0, x1 = int(max(0, cx - fw / 2)), int(min(w, cx + fw / 2))
    y0, y1 = int(max(0, cy - fw * 0.55)), int(min(h, cy + fw * 0.45))
    c = frame[y0:y1, x0:x1]
    return cv2.resize(c, (320, int(320 * c.shape[0] / max(1, c.shape[1]))))


def main(video, csvp, out, ts, full=False):
    d = pd.read_csv(csvp)
    cap = cv2.VideoCapture(video)
    tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        if os.environ.get("CROP"):  # x0,y0,x1,y1,scale - must match eyes.py crop run
            x0, y0, x1, y1, sc = os.environ["CROP"].split(",")
            fr = fr[int(y0):int(y1), int(x0):int(x1)]
            fr = cv2.resize(fr, None, fx=float(sc), fy=float(sc), interpolation=cv2.INTER_CUBIC)
        row = d.iloc[(d.t - t).abs().argmin()]
        if full or row.face != 1:
            tile = cv2.resize(fr, (480, int(480 * fr.shape[0] / fr.shape[1])))
            lab = f"{int(t//60)}:{int(t%60):02d}"
        else:
            tile = crop(fr, row)
            e = (row.ear_l + row.ear_r) / 2
            lab = f"{int(t//60)}:{int(t%60):02d}" + ("" if os.environ.get("NOLABEL") else f" EAR {e:.2f}")
        tile = cv2.copyMakeBorder(tile, 0, 26, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(tile, lab, (4, tile.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(tile)
    W = max(t.shape[1] for t in tiles)
    H = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    cols = 4 if not full else 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    args = sys.argv[1:]
    full = args[3] == "full"
    ts = [float(x) for x in args[4 if full else 3:]]
    main(args[0], args[1], args[2], ts, full)
