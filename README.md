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
- **Review and correction:** accept or reject any step, correct its instruction, drag its edges on the timeline (they snap to measured hand events), add a step the machine missed (N), rename an episode's task; undo and redo; every save is a version you can restore. Reviews live in `review.json` next to the clip's `annotation.json`, which is never changed, and every table and export uses the reviewed steps (rejected steps are left out).
- **Gold labels and accuracy:** the Review tab's *Gold labels* box turns a complete review into the clip's gold steps (every machine step accepted or rejected, missed steps added, every kept step worded), and opens a hands check: on 20 frames spread through the usable footage, say whether each hand is in view and drag its wrist and five fingertips into place (a loupe magnifies while dragging; double-click marks a covered point). Frames can start from the machine's points (quicker) or from scratch (unbiased). Gold lives in `gold.json` next to the clip. The Dataset page's *Accuracy* section, and `egoannot eval output`, score the machine's own output against it: steps matched (F1 at tIoU 0.75), step edges within 0.3 s, how often its words were kept, steps it missed, hands found, false hands, and point error in pixels (from-scratch frames reported on their own). Gold made by correcting the machine leans towards it, so treat those numbers as upper bounds until some clips are labelled from scratch.
- **Episodes:** steps are grouped into episodes (split at gaps over 3 s or unusable footage), each *ready* or *needs a look* with the reasons; per-hand atomic actions run from a hand's first grasp to its last release inside a step.
- **Privacy:** faces are found once per clip (`faces.npz`) and blurred in every frame sent to Gemini, in rendered videos, in thumbnails, in the LeRobot and MCAP exports, and as the studio plays a clip. The detector is OpenCV's YuNet, with rules measured on the samples: small, confident boxes only, and never on the wearer's own hands. It can miss faces seen side-on.
- **Recording check:** before a run, the New run sheet reads the video's frame timestamps and flags dropped frames or pauses, a frame rate different from the header's, and files shorter than their header says (partial downloads).
- **Dataset:** rebuilds and downloads the tables (now with `episodes` and `atomic_actions`), and exports a **LeRobot (v2.1) dataset** of the ready episodes (`egoannot lerobot`) and one **MCAP** file per clip for Foxglove and ROS 2 (`egoannot mcap`).

It uses the system font and loads nothing from the internet. It respects the system's reduced-motion, reduced-transparency and higher-contrast settings.

Keys: Space plays and pauses, the left and right arrows move one second, and comma and full stop move one frame. While reviewing: A accepts, R rejects, E edits the instruction, N adds a step at the playhead, J and K move to the next and previous step, Ctrl+Z / Ctrl+Shift+Z undo and redo, Ctrl+S saves. Escape closes the New run sheet.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[hands,gemini,studio,export,dev]"
```

On macOS or Linux use `.venv/bin/` instead of `.venv/Scripts/`.

Download the MediaPipe hand model into `models/`:

```bash
mkdir -p models && curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
curl -L -o models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx  # face blurring (Apache-2.0)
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

Score against the gold made in the studio (steps and hands, see *Gold labels and accuracy* above), or against a JSON file of hand-made steps (segment F1 at tIoU 0.75, frame accuracy, boundary error in frames):

```bash
.venv/Scripts/python -m egoannot.cli eval output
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
| `review.json`, `review_history/` | A person's decisions, corrections and added steps, every save kept as a version |
| `gold.json` | Gold steps frozen from a complete review, and the hands spot check |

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

## Stereo pipeline (Trinet Stereo takes)

A second, separate pipeline for Panoculon Trinet Stereo recordings (two 1920x1080 eyes, 70 mm baseline,
400 Hz IMU, hardware frame timing). It has its own config (`configs/stereo.yaml`), output folder
(`output_stereo/`), job queue and studio tab (**Stereo** in the sidebar), so it runs alongside
single-camera runs without touching them.

A take is the folder the camera writes: `takeNNNN_L.mp4`, `takeNNNN_R.mp4`, `takeNNNN_L.vts`,
`takeNNNN_R.vts`, `takeNNNN.imu` (plus `.tel`, `info.json`, an optional `calibration.json`). Download
suffixes such as `take0006_L-002.mp4` are fine.

```powershell
egoannot stereo takes samples_stereo
egoannot stereo check-calib samples_stereo/sample_07 --max-seconds 60
egoannot stereo run samples_stereo/sample_07 --max-seconds 180
egoannot stereo run samples_stereo/sample_07 --from-stage router --provider gemini
egoannot stereo export samples_stereo/sample_07
```

| Stage | What it does |
|---|---|
| SD Watcher | Finds takes in the inbox folders (and one folder down); a take is *ready* once its files stop growing |
| Sync Chunker | Pairs the eyes by `.vts` frame number (never by video position), lines the IMU up with `t_imu = t_cam + timeshift`, checks the recording (drops, eye mismatch, IMU rate and gaps, camera temperature), cuts chunks |
| Calibration Check | Uses the unit's calibration: `calibration.json` beside the take, else the one the camera stores in each MP4, else Panoculon's reference for the model. Measures the vertical offset of matched features between rectified eyes at full resolution (OK <= 1.5 px, CHECK <= 3 px, else RECALIBRATE) and refines pitch/roll only when that clearly helps |
| Stereo Depth | OpenCV SGBM (or SGBM+WLS) on the rectified eyes; a 320 px preview is kept |
| 3D Pose / Detector | MediaPipe hands in both eyes (both at once), matched on the same rows. The tracker's threshold is 0.3 (`hand_min_conf`), lower than single-camera, because a weak hand must be confirmed by the other eye. Missed hands are searched for again (`recover_hands`): where one eye found a hand, the other eye is searched in a crop on the same rows at the disparities its distance allows; where both lost a hand seen in 3D within the last second, both eyes are searched around its last place and it is kept only if the eyes agree. The palm's distance comes from the eyes (median over five palm joints); each finger joint's depth relative to the palm comes from MediaPipe's metric hand model, because per-joint disparity is too noisy for finger lengths (`hand_depth: per_point` keeps raw triangulation). A hand only one eye sees gets its distance from the depth map (for the right eye, by finding the palm along its row). Bone lengths are checked against the take's own median, for one-eye hands too (a distance read off the wrong surface scales every bone). Speed and contact use only hands both eyes placed |
| Kinematic Gate | Metric events: grasp/release (thumb-index gap, mm), contact (fingertip within the proximity trigger of the surface), motion start/stop (mm/s, head rotation removed with the gyro), IMU jolts, head turns |
| VLM Router | Per chunk: idle (no call), label (bulk model picks steps among measured events), escalate (strong model when a measured check fails or hands were mostly not seen in 3D); every decision is logged with its reason. Used boundaries are re-measured at full frame rate (on another thread, chunk by chunk, while the model labels the next chunk). The model's frames come from the left proxy video, which can be seeked |
| Exporters | MCAP (both eyes, calibration, depth, IMU, transforms, 3D hands as a Foxglove scene, events, steps, router decisions), Label Studio import files (`config.xml`, `tasks.json`), and `events.jsonl`, `imu.parquet`, `hands3d.parquet` |

**Task, step and each hand.** The router describes three levels in one model call per chunk: the task, the
steps, and what the left hand and the right hand are each doing (`hand_actions.json`). Each hand has its own
timeline, cut only at that hand's measured events (its grasp/release, contact, motion start/stop, entering or
leaving view), and those edges are re-measured at the full frame rate. Every item has a phrase for people
("picking up a cylinder from the tray") and a verb from the fixed hand-verb list plus the object. Gaps are filled
without a model: "out of view" where the hand was not seen, "idle" where it was seen but still. Each action is
checked against that hand's measurements (in view, moved or had an event, a grasp measured for grasp-type verbs, a
release near the end for release-type verbs, an "idle" hand not measured moving fast, and the same action on both
hands only when their palms were within 35 cm); a failed check goes to the strong model with the reason. The
model's tiles mark both hands even where the left eye missed one (the 3D hand is drawn where the left eye would
see it). The studio shows a live
caption (task, step, left, right) over the video and a lane per hand; MCAP has `/robophi/left_action` and
`/robophi/right_action`; Label Studio has a lane per hand; `hands3d.parquet` has per-frame `step`,
`left_action`, `right_action` (+ verb and object) columns.

**Gold labels and accuracy (stereo).** A take's *Gold labels* page has three parts:
- *Steps*: accept or reject every machine step, fix its words, move its edges to the playhead, add missed steps,
  then *Mark as gold* (same review format and gold file as single-camera clips).
- *Hand actions*: the same for every model-made action in the left and right lanes (phrase, verb, object, edges);
  "out of view" and "idle" stretches are filled by measurement and need no decision. Stored in `gold_stereo.json`.
- *3D hands*: on 20 fixed frames, click the wrist and five fingertips in the left eye, then the same spot in the
  right eye. The right click can only lie on the guide line (the fisheye epipolar curve, 0.1-1.5 m), so it snaps
  to it; the two clicks are triangulated with the take's calibration, so the gold is metric. Frames can start from
  the machine's points or from scratch (reported on their own).

The *Accuracy* section on the Stereo page (and `GET /api/stereo/accuracy`) scores the machine's original output:
steps (F1 at tIoU 0.75), hand actions (F1 at tIoU 0.5, verb and object right, edge error in ms and the share
within one frame, frame-by-frame verb agreement), and 3D hands (found, false, swapped, point error in mm for
two-eye and one-eye hands, depth error, share within 10/20 mm, pixel error per eye).

**Second opinions (EgoANT approach, open models, on a budget).**
- *Outline, candidates, judge* (after [EgoANT](https://github.com/ShuaiZhou302/EgoANT), MIT): the take-wide scene call
  also outlines the steps, and every chunk's call sees that outline, so a step is named the same way across chunks.
  The chunk call returns up to two other readings for each hand action it was unsure of. Per chunk, the doubtful
  hand actions (low confidence, a failed or warned check, real alternatives; at most `judge_max_items`) go to ONE
  judge call with a strip of denser frames, the readings and the measurements; it picks one or writes its own.
  This replaces the per-action second-opinion calls, so it costs at most one call per chunk.
- *Touch edges* (`depth_check: ffs`): [Fast-FoundationStereo](https://huggingface.co/nvidia/fast-foundationstereo)
  (NVIDIA Open Model Agreement, ONNX) re-measures the fingertip-to-surface gap on the frame of each touch edge a label
  uses, nearest-the-trigger first, `depth_checks_per_min` per minute. A disagreement does not move the edge: it is a
  warned check that sends the action to the judge and to review. No check runs on a take whose calibration check
  failed, and a gap the model cannot have measured (fingertip far behind the surface, or over 40 cm in front) gives
  no verdict.
- *Held objects* (`segmentation: sam2.1-tiny`, experimental, off by default: on Sample 3 most boxes landed beside
  the held object, and the mask score did not tell good from bad): SAM 2.1 Tiny (Apache-2.0, ONNX from onnx-community), prompted between
  thumb and index and away from the palm, outlines what the hand holds on one full-resolution frame per hand action
  (longest first, `masks_per_min`), during the re-measure pass. The box goes into `hand_actions.json`, Label Studio
  (as a box to check) and Rerun; it never changes a label.
- *Rerun*: `exports/<take>.rrd` (both hands in 3D, depth as a point cloud, the left video with 2D hands and object
  boxes, speed / gap / IMU traces, events, step and per-hand labels on one timeline). *Open in Rerun* on the take page.

On this laptop's CPU the two models take seconds per frame (SAM ~4 s, the stereo model ~8 s per strip; the Intel
GPU via DirectML was no faster and the stereo model crashed it), hence the budgets. With an NVIDIA GPU and
`onnxruntime-gpu` they run on CUDA automatically. Model files go in `models/sam2.1_tiny_onnx/` and
`models/fast_foundationstereo/`; without them both checks are skipped. SAM 3 would allow text prompts ("metal
cylinder"), but its weights are gated on Hugging Face and need PyTorch; it is not wired in.

**Takes with missing files.** Only the two videos are required. A missing `.vts` borrows the other eye's timing
(the eyes are then paired by position in the video, and the health check says so); no `.imu` means no jolt or
head-turn events and no head-motion removal.

**Exact frames.** Every hand event is first found on the analysed frames (every 6th camera frame at 5 fps), so
its true frame lies between two analysed frames whose state is known. Only that bracket is measured at the full
frame rate: the edge is the first frame from which the new state holds through the event frame (a one-frame
flicker does not count). If the bracket disagrees with the event, the event keeps its analysis-rate time
(`kept`). Frames shared by nearby events are measured once. On Sample 7 most `kept` edges are contacts whose
fingertip gap hovers around the trigger; they become exact once the trigger is tuned against gold.

**Speed.** The first pass decodes the next frames on its own thread and runs both eyes' trackers, the depth match
and the face detectors at the same time (`workers`; OpenCV's own threads are capped at 2 meanwhile). Proxy frames between analysed pairs are searched
for faces only when a face was found in that eye at either end; every analysed pair is still searched in both eyes.

Each stage is keyed on its inputs and parameters, so changing one parameter re-runs only the stages from
the one that uses it. The studio's parameter panel edits the same settings and saves presets to
`configs/stereo_presets/`.

**Label Studio:** create a project, paste `exports/labelstudio/config.xml` as the labelling interface and
import `tasks.json`. The video is the take's proxy (`output_stereo/<take>/proxy_L.mp4`); with Label
Studio's local file serving pointed at the RoboPhi folder the default URL prefix works as is.

## Benchmark tasks for Harbor (task factory)

Turns a processed stereo take into visual questions about the wearer's hands whose answers the stereo camera
**measured** (no human labels), packaged as [Harbor](https://harborframework.com) 0.25 tasks, validated, and run
against vision-language models. Design, assumptions and results: [TECHNICAL.md](TECHNICAL.md).

| Task type | Question (one per task) | Answer measured from |
|---|---|---|
| depth | Which hand is closer to the camera? | 3D palm distance, both eyes |
| grip | In which of two images is this hand's thumb-index gap wider? | 3D thumb-tip to index-tip distance |
| motion | Which hand moves more over these images? | palm speed with head rotation removed (gyro) |
| contact, timing | experimental, off by default | fingertip-to-surface gap (unreliable at surface edges) |

**Run it from scratch** (Docker running; Harbor 0.25 in its own Python 3.12+ environment: `pip install -r docker/harbor-requirements.txt`, the exact versions it was tested with):

```powershell
docker build -t robophi .
# 1. the stereo pipeline on the 25-second demo take (samples_stereo/demo, from the release assets)
docker run --rm -v "${PWD}\samples_stereo\demo:/app/samples_stereo/demo" -v "${PWD}\output_stereo:/app/output_stereo" robophi egoannot stereo run samples_stereo/demo --provider none
# 2. pick clear-cut moments and write Harbor tasks (+ manifest.json)
docker run --rm -v "${PWD}:/work" -w /work robophi egoannot bench build output_stereo/demo-take0006 samples_stereo/demo --out bench_out/demo
# 3. validate: structure and leak checks, grader mutants, Harbor nop (must score 0) and oracle (must score 1)
egoannot bench validate bench_out/demo
# 4. evaluate models through Harbor (needs GEMINI_API_KEY in .env)
egoannot bench evaluate bench_out/demo --model gemini-3.8-flash --out bench_out/eval_demo
```

Steps 3 and 4 run on the host because they drive Harbor, which starts its own containers. Any Harbor command works
on the tasks directly, e.g. `harbor run -p bench_out/demo -a oracle -k 1 -o jobs -y`, or with the Gemini agent:
`-a harbor_agents.gemini_vlm:GeminiVLMAgent -m gemini-3.8-flash` (repository root on `PYTHONPATH`).

**What one task holds.** `instruction.md` (the question and the answer format, the only text the agent sees);
`environment/` (a pinned `ubuntu:24.04` image with the images in `/app/frames/`: faces blurred, no metadata, nothing
else); `tests/` (a standard-library grader in its own pinned `python:3.12-slim` container with no network; it reads
only the artifact `/app/answer.json`); `solution/solve.sh` (the measured answer, for Harbor's oracle); `task.toml`
(source take, frame times, the measurements, the calibration verdict and the pipeline commit).

**What makes a moment a task.** The take's calibration check passed; both eyes placed the hand in every frame used;
the head turned under 30 deg/s (sharp images); the measurement is far from the decision line (e.g. palms 8 cm apart
or more) and the neighbouring frames agree; tasks of one type are 2 s apart; answers are balanced, so always giving
one answer scores exactly 50%. Selection is seeded per take, so a build is repeatable.

## Layout

| Path | What it holds |
|---|---|
| `egoannot/` | The pipeline package |
| `egoannot/bench/` | The task factory: `measure.py` (moments), `package.py` (Harbor tasks), `grader.py`, `validate.py`, `evaluate.py` |
| `harbor_agents/` | `gemini_vlm.py`: a Harbor agent that answers a task with a Gemini vision model |
| `egoannot/studio/` | The Annotation Studio: server (`server.py`, `jobs.py`) and web page (`static/`) |
| `tests/` | Automated tests |
| `egoannot/stereo/` | The stereo pipeline (Trinet readers, stages, studio API) |
| `configs/` | `default.yaml` (every setting with its default), `samples.yaml` (an example run config) and `stereo.yaml` (the stereo pipeline) |

Every threshold lives in `egoannot/config.py`, so a run is reproducible from its config file.
