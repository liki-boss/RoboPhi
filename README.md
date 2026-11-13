# Robo Phi annotation pipeline (`egoannot`)

Turns first-person (head-mounted) video of people at work into frame-level training labels for robots.

One video in; out come:

- unusable footage spans
- hand keypoints on every frame
- measured hand events
- timed steps with instructions and per-hand actions
- a scene description
- a confidence and review flag for every label
- an annotated video to watch it all

## How it works

1. **Measure every frame.**
   - A quality gate marks dark, blurred, frozen or blocked footage.
   - Camera motion is estimated so hand motion can be measured relative to the scene.
   - MediaPipe Hand Landmarker tracks 21 keypoints per hand, run on two overlapping square views of the frame.
   - Detections are linked into tracks by position, and each track takes the left/right side most of its detections voted for.
2. **Mark candidates.** Moments when a hand closes, opens, enters, leaves, starts moving or comes to rest become numbered boundary candidates (B1, B2, …).
3. **Label with Gemini.**
   - Gemini reads compact, timestamped contact sheets with the candidates drawn on.
   - It returns the steps as validated JSON.
   - It picks every boundary from the candidate list, so it never invents a timestamp.
4. **Verify every label.**
   - Each step is checked against the measurements: hand presence, which hand is acting, grasp and release evidence, duration, footage quality and label form.
   - It is then given a confidence.
   - Steps that fail a check get a second Gemini opinion, then go to a review queue.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[hands,gemini,dev]"
```

On macOS or Linux use `.venv/bin/` instead of `.venv/Scripts/`.

Download the MediaPipe hand model into `models/`:

```bash
mkdir -p models && curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

API keys:

1. Copy `.env.example` to `.env`.
2. Paste a Gemini API key from Google AI Studio after `GEMINI_API_KEY=`.
3. Optionally add a second key as `GEMINI_API_KEY_FALLBACK`. It is used when the first key's daily quota runs out.

`.env` is ignored by git.

## Commands

Annotate a video, or every video in a folder:

```bash
.venv/Scripts/python -m egoannot.cli run path/to/videos --out output --config configs/samples.yaml
```

Write an annotated video for every clip (`output/<clip>/annotated.mp4`):

```bash
.venv/Scripts/python -m egoannot.cli render output
```

Rebuild the dataset tables, with spreadsheet copies:

```bash
.venv/Scripts/python -m egoannot.cli export output --csv
```

Score against hand-made labels (segment F1 at tIoU 0.75, frame accuracy, boundary error in frames):

```bash
.venv/Scripts/python -m egoannot.cli eval output gold.json
```

Run the tests (synthetic data only, no network):

```bash
.venv/Scripts/python -m pytest -q
```

Add `--provider none` to `run` for the measurement layers only, with no Gemini calls.

## Outputs

Per clip, in `output/<clip>/`:

| File | Contents |
|---|---|
| `annotation.json` | Everything for the clip |
| `perception.npz` | Raw detections, hand tracks and camera motion (cached, so re-runs skip tracking) |
| `annotated.mp4` | The rendered video |

Across all clips, in `output/annotations/`:

| File | Contents |
|---|---|
| `actions` | One row per step |
| `frames` | One row per frame: step, per-hand action, measurements |
| `hands` | Keypoints per frame |
| `scene` | One row per clip |
| `unusable` | Unusable footage spans |
| `review_queue.jsonl` | Steps that need a person |
| `summary.json` | Totals, review rate and cost |

## Layout

| Path | What it holds |
|---|---|
| `egoannot/` | The pipeline package |
| `tests/` | Automated tests |
| `configs/` | `default.yaml` (every setting with its default) and `samples.yaml` (an example run config) |

Every threshold lives in `egoannot/config.py`, so a run is reproducible from its config file.
