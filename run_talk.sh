#!/usr/bin/env bash
# Run the full analysis of one or more talks with the settings recorded in talks.tsv.
#
#   ./run_talk.sh <youtube_id> [<youtube_id> ...]
#   ./run_talk.sh all
#
# The slow extraction steps (download, transcribe, diarize, eyes, pose) are skipped when
# their output already exists in out/, so re-running only recomputes the stats.
# Delete out/<id>.* to start a talk from scratch.
#
# talks.tsv columns (tab-separated, "-" = not used / whole recording):
#   id            YouTube id; the video is media/<id>.mp4
#   label         human-readable name
#   lang          en | he (transcription language)
#   speakers      yes = diarize, and only count the time when I'm the one speaking
#   eyes          crop = speaker inset (eye_box, eye_scale) | full = whole frame | - = skip
#                 (a box next to "-" is the one tried; the face was too small to measure)
#   eye_box       x0,y0,x1,y1 crop for eyes.py, in full-frame pixels
#   eye_scale     upscale factor for the eye crop
#   pose_box      x0,y0,x1,y1 crop for pose.py
#   pose_scale    upscale factor for the pose crop
#   speech_window  t0-t1 seconds for speech.py (e.g. to drop the host intro or Q&A)
#   diction_window t0-t1 seconds for diction.py
#   body_window    t0-t1 seconds for body_stats.py
#
# The windows are the ones the published numbers were computed with, which is why they
# sometimes differ slightly between stages.
set -euo pipefail
cd "$(dirname "$0")"

[[ $# -ge 1 ]] || { echo "usage: $0 <youtube_id>... | all" >&2; exit 1; }
py() { .venv/bin/python -I "$@"; }
win() { [[ "$1" == "-" ]] && return 0; echo "${1%-*} ${1#*-}"; }  # "120-1800" -> "120 1800"

run_one() {
  local id=$1 row
  row=$(awk -F'\t' -v id="$id" '$1 == id' talks.tsv)
  [[ -n "$row" ]] || { echo "$id: not in talks.tsv" >&2; return 1; }
  local _ label lang speakers eyes eye_box eye_scale pose_box pose_scale speech_window diction_window body_window
  IFS=$'\t' read -r _ label lang speakers eyes eye_box eye_scale pose_box pose_scale speech_window diction_window body_window <<<"$row"
  echo "===== $id  $label"
  mkdir -p media out
  local src="media/$id.mp4" o="out/$id"
  [[ -f "$src" ]] || yt-dlp -q -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]" \
    --merge-output-format mp4 -o "media/$id.%(ext)s" "https://www.youtube.com/watch?v=$id"

  # words, and who is speaking
  [[ -f "$o.words.json" ]] || py scripts/transcribe.py "$src" "$o.words.json" "$lang"
  local spk=""
  if [[ "$speakers" == "yes" ]]; then
    [[ -f "$o.speakers.json" ]] || py scripts/diarize.py "$o.words.json" "$src" "$o" >/dev/null
    spk="$o.speakers.json"
  fi

  # voice
  echo "-- speech"
  # shellcheck disable=SC2046  # word-splitting the window into t0 t1 is intended
  SPEAKERS=$spk py scripts/speech.py "$o.words.json" "$src" "$o" $(win "$speech_window")
  echo "-- diction"
  # shellcheck disable=SC2046
  SPEAKERS=$spk py scripts/diction.py "$o.words.json" "$src" "$o" $(win "$diction_window")

  # eyes
  if [[ "$eyes" != "-" ]]; then
    local csv width
    if [[ "$eyes" == "crop" ]]; then
      csv="$o.crop.eyes.csv"
      [[ -f "$csv" ]] || py scripts/eyes.py "$src" "$csv" 5 "$eye_box" "$eye_scale" 2>/dev/null
      IFS=, read -r x0 _ x1 _ <<<"$eye_box"
      width=$(awk -v a="$x0" -v b="$x1" -v s="$eye_scale" 'BEGIN { printf "%d", (b - a) * s }')
    else
      csv="$o.eyes.csv"
      [[ -f "$csv" ]] || py scripts/eyes.py "$src" "$csv" 5 2>/dev/null
      width=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$src")
    fi
    echo "-- eyes"
    SPEAKERS=$spk py scripts/eye_stats.py "$csv" "$width" "$o"
    py scripts/eye_speech.py "$o.eyestats.json" "$o.words.json" "$csv" >"$o.eye_speech.txt"
    head -3 "$o.eye_speech.txt"
  fi

  # body
  if [[ "$pose_box" != "-" ]]; then
    [[ -f "$o.pose.csv" ]] || py scripts/pose.py "$src" "$o.pose.csv" 5 "$pose_box" "$pose_scale" 2>/dev/null
    echo "-- body"
    # shellcheck disable=SC2046
    SPEAKERS=$spk py scripts/body_stats.py "$o.pose.csv" "$o" $(win "$body_window")
  fi
}

if [[ "$1" == "all" ]]; then
  set -- $(awk -F'\t' 'NR > 1 { print $1 }' talks.tsv)
fi
for id in "$@"; do run_one "$id"; done
