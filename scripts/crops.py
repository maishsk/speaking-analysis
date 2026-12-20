"""Grid of enlarged crops of a fixed region at evenly spaced times.

Usage: python crops.py <video> <out.jpg> x0 y0 x1 y1 t_start t_end n [cols]
"""
import sys

import cv2
import numpy as np


def main(video, out, x0, y0, x1, y1, ts, te, n, cols=6):
    cap = cv2.VideoCapture(video)
    tiles = []
    for t in np.linspace(ts, te, n):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        c = fr[y0:y1, x0:x1]
        scale = 300 / c.shape[1]
        c = cv2.resize(c, (300, int(c.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        c = cv2.copyMakeBorder(c, 0, 24, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(c, f"{int(t // 60)}:{int(t % 60):02d}", (4, c.shape[0] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(c)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], *map(int, a[2:6]), float(a[6]), float(a[7]), int(a[8]), int(a[9]) if len(a) > 9 else 6)
