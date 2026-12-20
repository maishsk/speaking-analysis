"""Stats + verification sheet for a cropped eye run.
Usage: python check.py <id> <x0,y0,x1,y1> <scale> [t_end]
Sheet rows 1-2: 8 longest flagged closures; rows 3-4: 8 random face frames."""
import json, os, subprocess, sys
import pandas as pd
vid, box, sc = sys.argv[1:4]; t_end = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
x0, y0, x1, y1 = map(int, box.split(",")); width = int((x1 - x0) * float(sc))
py = ".venv/bin/python"
print(vid, subprocess.run([py, "-I", "scripts/eye_stats.py", f"out/{vid}.crop.eyes.csv", str(width), f"out/{vid}"], capture_output=True, text=True).stdout.strip())
ep = json.load(open(f"out/{vid}.eyestats.json"))
flag = sorted([e for e in ep["closed"] if e[0] < t_end], key=lambda r: r[1] - r[0], reverse=True)[:8]
d = pd.read_csv(f"out/{vid}.crop.eyes.csv"); d = d[(d.face == 1) & (d.t < t_end) & (d.yaw.abs() < 30)]
rnd = sorted(d.sample(8, random_state=1).t)
ts = sorted(round((a + b) / 2, 1) for a, b in flag) + [round(t, 1) for t in rnd]
subprocess.run([py, "-I", "scripts/sheet.py", f"media/{vid}.mp4", f"out/{vid}.crop.eyes.csv", f"out/check_{vid}.jpg"] + [str(t) for t in ts],
               env={**os.environ, "CROP": f"{box},{sc}"})
