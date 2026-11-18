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
4. **Map the scene (optional).** Visual SLAM recovers the camera's path and a sparse 3D map of the scene, with the hands masked out so they do not drag the map. See *SLAM* below.
5. **Verify every label.**
   - Each step is checked against the measurements: hand presence, which hand is acting, grasp and release evidence, duration, footage quality and label form.
   - It is then given a confidence.
   - Steps that fail a check get a second Gemini opinion, then go to a review queue.

## Annotation Studio (local web interface)

```bash
.venv/Scripts/python -m egoannot.cli studio
```

Then open http://127.0.0.1:8765. It runs on this machine only.

A workspace laid out like a video editor, in a light and a dark theme. It follows the system setting; the switch at the bottom of the sidebar overrides it. The sidebar holds the library, the clip list and live job activity. Each annotation type keeps one colour everywhere, taken from a palette checked for colour-blind separation and contrast on both themes; accepted / review / failed use separate status colours.

- **Overview:** the clip you were last working on, the nine annotation types with a figure for each across the library, totals and recent clips.
- **Clips:** every annotated clip as a card with a still from the footage; filter and search.
- **New run** (a sheet over the current page): pick a sample or drop in a video, then choose:
  - Gemini labelling on or off
  - the 3D map on or off
  - how much of the video to use (30 s, 1 min, 3 min or all)
  - optionally, the task

  It shows what the run will produce and a rough time.
- **Jobs:** run one at a time in the background, with each stage's progress, the live output and a cancel button. The sidebar shows the running job from any page.
- **Each clip** opens in an editor:
  - the video with hands, hand events, the current step and a 3D map inset drawn over it, each layer switchable
  - a timeline with one lane per annotation type (planned types shown dashed); drag anywhere on it to scrub
  - an inspector with one tab per annotation type:
    - **Built:** Actions & steps (with the current step and its checks), Hands & pose, Scene, 3D map (drag to turn it; flick to spin), Quality and Review
    - **Planned:** Objects, Gaze, Audio and Intent
- **Dataset:** rebuilds and downloads the tables.

It uses the system font and loads nothing from the internet. It respects the system's reduced-motion, reduced-transparency and higher-contrast settings.

Keys: Space plays and pauses, the left and right arrows move one second, and comma and full stop move one frame. Escape closes the New run sheet.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[hands,gemini,studio,dev]"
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

Camera path and 3D map for every clip (`slam.npz`, `trajectory.txt`, `map.ply`), using the cached hand tracks:

```bash
.venv/Scripts/python -m egoannot.cli slam output
```

Or set `slam: {enabled: true}` in the config to run it inside `run`.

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

## SLAM

Monocular, keyframe-based visual SLAM written on OpenCV and NumPy: CPU only, no GPL or non-commercial code.

- **Tracking:** corners are followed frame to frame with optical flow, skipping the wearer's hands and forearms.
- **Starting a map:** the first two views with enough sideways movement start a map.
- **Locating frames:** every later frame is located against the map.
- **Keyframes:** each keyframe adds points and refines the last few keyframes together (bundle adjustment).
- **Losing track:** when tracking is lost, for example in dark footage, a new map segment starts.

| File | Contents |
|---|---|
| `slam.npz` | Per-frame camera pose, status and segment; map points and colours; wrist positions in the map |
| `trajectory.txt` | Camera path in TUM format (`time x y z qx qy qz qw`), one block per segment |
| `map.ply` | Coloured point cloud with a segment id per point; opens in MeshLab or CloudCompare |

The per-frame table gets `slam_located`, `slam_segment`, `slam_units`, `cam_x … cam_qw` and `left/right_wrist_x/y/z`.

The annotated video gets a top-down map inset in the bottom-left corner.

**Scale.** One camera cannot measure distance, so each segment is in its own units (one unit = the median scene depth when it started).

Where the wearer's hands are tracked, their known size gives a rough metric scale. It is applied only when the estimates agree within 35%, and `slam_units` says which.

**Measured accuracy (synthetic scenes with a known camera path):**

| Motion | Position error | Rotation error |
|---|---|---|
| Walking | under 1% of the path | under 0.3° |
| Seated, mostly turning the head | position is not reliable | about 2° |

**Real footage (three 3-minute workstation clips):**

- 85 to 96% of frames are located.
- The middle observation fits within 0.6 to 1.4 pixels, but a tail does not (90th percentile 3 to 11 pixels), mostly points on cloth or objects being moved.
- Maps break often: 18 to 50 separate maps per clip, the largest covering 5 to 22% of it, because heads turn fast and some surfaces have little texture.

**Limits:**

- A seated worker barely moves, so position is weak.
- Lost tracking starts a new, unconnected map: there is no loop closure yet.
- Lens distortion is assumed to be zero.

## Layout

| Path | What it holds |
|---|---|
| `egoannot/` | The pipeline package |
| `egoannot/studio/` | The Annotation Studio: server (`server.py`, `jobs.py`) and web page (`static/`) |
| `tests/` | Automated tests |
| `configs/` | `default.yaml` (every setting with its default) and `samples.yaml` (an example run config) |

Every threshold lives in `egoannot/config.py`, so a run is reproducible from its config file.
