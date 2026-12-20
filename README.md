# speaking-analysis

A folder of small Python scripts that measure how I present: eye contact, closed eyes, gestures, pace, pitch and diction. Everything runs locally on a Mac.

The background and results are in two blog posts:

- Part 1, the findings: [What AI Found When It Watched 18 of My Talks](https://blog.technodrone.cloud/2026/12/ai-watched-my-conference-talks.html)
- Part 2, how it works: [Under the hood: the models that watched my talks](https://blog.technodrone.cloud/2026/12/models-that-watched-my-talks.html)

This is a personal project, not a product. Thresholds were tuned on my own face, glasses and recordings. Read the scripts before you trust a number.

## What it uses

| Step | Tool |
| --- | --- |
| Face mesh, eye aspect ratio, head pose | [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) |
| Body pose | [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) (heavy) |
| Transcript with word timestamps | Whisper large-v3-turbo via [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) |
| Who is speaking | [Resemblyzer](https://github.com/resemble-ai/resemblyzer) voice embeddings |
| Pitch and loudness | [Praat](https://www.fon.hum.uva.nl/praat/) via [parselmouth](https://github.com/YannickJadoul/Parselmouth) |
| Video frames and contact sheets | OpenCV, ffmpeg |

## Setup

Requires macOS on Apple Silicon (for MLX), Python 3.12, and ffmpeg. yt-dlp is optional, for YouTube URLs.

```bash
brew install ffmpeg yt-dlp
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# MediaPipe models (measure.sh fetches the face model on first run)
mkdir -p models
curl -fsSL -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -fsSL -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

The Whisper model (about 1.6 GB) is downloaded from Hugging Face on the first transcription.

## Quick start: a rehearsal recording

For a webcam or phone recording where your face fills a good part of the frame:

```bash
./measure.sh rehearsal.mp4            # or a YouTube URL
./measure.sh rehearsal.mp4 dry-run-2  # optional label for the output files
```

It prints the eye stats (`pct_low_frames`, `closed_eps_per_min`, ...) and the speech stats (`wpm_overall`, fillers, `pitch_sd_semitones`, ...), and writes everything to `practice/<label>.*`. The targets at the end are mine, taken from my own Q&A numbers. Replace them with yours.

## Full pipeline: a conference recording

Conference videos usually show the speaker in a small inset, so you crop and upscale it first. Each talk's settings live in one row of `talks.tsv`: language, whether to filter to my voice, the crop box and scale for the eyes and for the pose, and the time windows (to drop a host intro or the Q&A). `run_talk.sh` runs everything for a talk from that row:

```bash
./run_talk.sh 4tRXaRDQEAY     # one talk
./run_talk.sh all             # every talk in talks.tsv
```

It downloads the video to `media/` if needed and writes everything to `out/<id>.*`. The slow steps (transcription, diarization, face and pose tracking) are skipped when their output already exists, so a re-run only recomputes the stats. The column meanings are at the top of `run_talk.sh`.

To add a talk, add a row. To find the crop box, grab a frame (`ffmpeg -ss 600 -i media/<id>.mp4 -frames:v 1 frame.jpg`), read the inset's pixel coordinates, then check them with a contact sheet:

```bash
py() { .venv/bin/python -I "$@"; }
py scripts/crops.py media/<id>.mp4 out/crops_<id>.jpg x0 y0 x1 y1 60 1800 12        # 12 crops across the talk
py scripts/check.py <id> x0,y0,x1,y1 scale                                         # after eyes.py: 8 closures + 8 random frames
py scripts/pose_sheet.py <id> x0,y0,x1,y1 scale out/pose_<id>.jpg LABEL 120 300 600  # skeleton drawn on frames
```

The windows in `talks.tsv` are the ones my published numbers came from, which is why speech, diction and body sometimes use slightly different ones.

## Scripts

| Script | What it does |
| --- | --- |
| `measure.sh` (repo root) | One-command run on a rehearsal recording (eyes + speech) |
| `run_talk.sh` (repo root) | Full analysis of a talk, with the settings from `talks.tsv` |
| `eyes.py` | Per-frame face metrics: eye aspect ratio (EAR), blink blendshapes, head yaw/pitch/roll |
| `eye_stats.py` | Per-talk baseline (90th percentile EAR), closed (< 40%) and lowered (< 70%) episodes, summary stats |
| `eye_speech.py` | Joins closed-eye episodes to the transcript: was I talking, and what was I saying |
| `transcribe.py` | Whisper with a filler-heavy `initial_prompt` so it keeps the "um"s |
| `diarize.py` | Labels each transcript segment as me or someone else, from a reference voiceprint |
| `speech.py` | Pace, pauses, fillers, hedge phrases ("kind of", "so,"), pitch variation in semitones |
| `diction.py` | Trailing off, uptalk, emphasis and clarity proxies |
| `pose.py` | Per-frame body landmarks (13 of MediaPipe's 33) |
| `body_stats.py` | Gestures, hand to face (wrist near the nose for 1 s or more), arms crossed, turned away, stance, all in shoulder-widths |
| `check.py` | Eye stats plus a contact sheet: 8 longest closures and 8 seeded random frames |
| `sheet.py`, `strip.py`, `crops.py`, `montage.py`, `pose_sheet.py` | Contact sheets and image grids for checking results by eye |
| `openclose.py` | Prints the first ~40 s and last ~60 s of what I said, to review openings and closings |

### Environment variables

| Variable | Used by | Meaning |
| --- | --- | --- |
| `SPEAKERS` | `eye_stats.py`, `speech.py`, `diction.py`, `body_stats.py` | Path to a `.speakers.json`; only count the time when I am the one speaking |
| `REF_VOICE` | `diarize.py` | Reference voice as `file[,start_s,end_s]`. The default is my own solo talk, so set this to a solo recording of yourself |
| `CROP` | `sheet.py` | `x0,y0,x1,y1,scale`, must match the `eyes.py` run |
| `NOLABEL` | `sheet.py` | Leave the EAR value off the tiles |

## Known limitations

- Faces narrower than 70 px are not measured; the talk is reported as not measurable.
- It can't tell closed eyes from eyes looking down at a laptop.
- Stance and stepping only run when both ankles are visible in at least 25% of frames.
- Hebrew filler words were not captured reliably by Whisper.
- Diarization only answers "me or not me", and assumes at most one other main voice.
- Frame sampling assumes a constant frame rate, and the stats scripts assume 5 fps sampling.
