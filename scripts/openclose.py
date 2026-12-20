"""Print Maish's first ~40 s and last ~60 s of speech in a window.
Usage: python openclose.py <id> [t0] [t1]"""
import bisect, json, os, sys
vid = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0; t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
r = json.load(open(f"out/{vid}.words.json"))
W = [w for s in r["segments"] for w in s.get("words", []) if t0 <= w["start"] <= t1]
sp = f"out/{vid}.speakers.json"
if os.path.exists(sp):
    segs = json.load(open(sp))["segments"]; st = [x["start"] for x in segs]
    W = [w for w in W if segs[max(bisect.bisect_right(st, w["start"] + .05) - 1, 0)]["maish"]]
t = lambda ws: " ".join(w["word"].strip() for w in ws)
print("OPEN:", t([w for w in W if w["start"] < W[0]["start"] + 40]))
print("CLOSE:", t([w for w in W if w["start"] > W[-1]["end"] - 60]))
