"""Contact sheet of cropped frames with the detected skeleton drawn on, for checking pose labels.

Usage: python pose_sheet.py <vid> <x0,y0,x1,y1> <scale> <out.jpg> <label> t1 t2 ...
"""
import sys

import cv2
import numpy as np
import pandas as pd

BONES = [("ls", "rs"), ("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw"), ("ls", "lh"), ("rs", "rh"),
         ("lh", "rh"), ("lh", "lk"), ("lk", "la"), ("rh", "rk"), ("rk", "ra")]


def main(vid, box, sc, out, label, ts):
    x0, y0, x1, y1 = map(int, box.split(",")); sc = float(sc)
    d = pd.read_csv(f"out/{vid}.pose.csv")
    cap = cv2.VideoCapture(f"media/{vid}.mp4")
    tiles = []
    for t in ts:
        row = d.iloc[(d.t - t).abs().argmin()]
        cap.set(cv2.CAP_PROP_POS_MSEC, row.t * 1000)
        ok, fr = cap.read()
        fr = cv2.resize(fr[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        h, w = fr.shape[:2]
        if row.ok == 1:
            P = lambda k: (int(row[f"{k}_x"] * w), int(row[f"{k}_y"] * h)) if row[f"{k}_v"] > 0.5 else None
            for a, b in BONES:
                pa, pb = P(a), P(b)
                if pa and pb:
                    cv2.line(fr, pa, pb, (0, 220, 255), 2)
            for k in ("lw", "rw"):
                if P(k):
                    cv2.circle(fr, P(k), 7, (60, 60, 255), -1)
        fr = cv2.resize(fr, (260, int(260 * h / w)))
        fr = cv2.copyMakeBorder(fr, 0, 24, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(fr, f"{label} {int(row.t // 60)}:{int(row.t % 60):02d}", (4, fr.shape[0] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(fr)
    H = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], a[5], [float(x) for x in a[6:]])
