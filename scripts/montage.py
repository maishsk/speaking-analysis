"""Labelled crops (not face-centred) from several videos. spec = vid|t|x0,y0,x1,y1|label
Usage: python montage.py <out.jpg> <cols> <height> spec..."""
import sys, cv2, numpy as np
out, cols, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); tiles = []
for s in sys.argv[4:]:
    vid, t, box, lab = s.split("|"); x0, y0, x1, y1 = map(int, box.split(","))
    cap = cv2.VideoCapture(f"media/{vid}.mp4"); cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000); ok, f = cap.read()
    c = f[y0:y1, x0:x1]; c = cv2.resize(c, (int(H * c.shape[1] / c.shape[0]), H), interpolation=cv2.INTER_CUBIC)
    c = cv2.resize(c, (int(H * 0.8), H)) if c.shape[1] > H * 0.8 else c
    c = cv2.copyMakeBorder(c, 0, 26, 0, int(H * 0.8) - c.shape[1], cv2.BORDER_CONSTANT)
    cv2.putText(c, lab, (5, H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(c)
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
