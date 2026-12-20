#!/usr/bin/env bash
# Measure eye contact + delivery on a rehearsal recording (webcam or phone, face filling a good part of the frame).
#
#   ./measure.sh <video-file-or-youtube-url> [label]
#
# Prints: % of on-camera time with eyes lowered/closed, sustained closures per minute,
#         words per minute, fillers, pitch variation. Targets come from your own Q&A baseline.
# For conference recordings with a small speaker inset, add the talk to talks.tsv and use run_talk.sh.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <video-file-or-youtube-url> [label]" >&2
  exit 1
fi
src="$1"; label="${2:-$(date +%Y%m%d-%H%M)}"
# resolve a local file path before changing directory, so relative paths work from anywhere
if [[ "$src" != http* ]]; then
  [[ -f "$src" ]] || { echo "no such file: $src" >&2; exit 1; }
  src="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
fi
cd "$(dirname "$0")"

for tool in ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { echo "$tool not found (brew install ffmpeg)" >&2; exit 1; }
done
[[ -x .venv/bin/python ]] || { echo "no .venv here, see README.md for setup" >&2; exit 1; }
if [[ ! -f models/face_landmarker.task ]]; then
  mkdir -p models
  curl -fsSL -o models/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
fi

mkdir -p practice media
if [[ "$src" == http* ]]; then
  yt-dlp -q -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]" --merge-output-format mp4 -o "media/$label.%(ext)s" "$src"
  src="media/$label.mp4"
fi
width=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$src")
echo "== eyes"
.venv/bin/python -I scripts/eyes.py "$src" "practice/$label.eyes.csv" 5 >"practice/$label.eyes.log" 2>&1 \
  || { echo "eyes.py failed, see practice/$label.eyes.log" >&2; exit 1; }
.venv/bin/python -I scripts/eye_stats.py "practice/$label.eyes.csv" "$width" "practice/$label"
echo "== speech"
.venv/bin/python -I scripts/transcribe.py "$src" "practice/$label.words.json"
.venv/bin/python -I scripts/speech.py "practice/$label.words.json" "$src" "practice/$label"
cat <<'EOF'

Targets (your own Q&A level at Voxxed 2023):
  pct_low_frames      <= 15   (talk average was 31-70)
  closed_eps_per_min  <= 1.5  (talk average was 3.3-10.5)
  wpm_overall         150-160 (talks were 170-184)
EOF
