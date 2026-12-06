# Robo Phi task factory: technical explanation

Innodata AI Hackathon, Track 2 (Visual Problem and Model Evaluation).

## The visual problem

**Image family:** first-person frames from a head-mounted stereo camera, looking down at a worker's hands on a
factory floor (Panoculon Trinet Pro Stereo V5: two fisheye eyes 69.4 mm apart, hardware frame timestamps, 400 Hz
IMU).

**Problem with practical impact:** robots learn manipulation from video of human hands, and vision-language models
are increasingly asked to label that video (which hand acts, how far away, grasp opening or closing). Whether they
can actually read hands in this view is rarely measured, because the usual answer keys are human labels made from
flat images. Depth, grip width and hand speed are exactly what a person cannot judge reliably from one image, and
exactly what a calibrated stereo camera measures.

**What we built:** a pipeline that turns a raw stereo recording into Harbor tasks whose answers were measured, proves
every task valid, and runs models on them.

## Pipeline

1. **Stereo pipeline** (`egoannot stereo run`, existing Robo Phi code):
   - pairs the eyes by hardware frame number;
   - reads the unit's own calibration from the MP4 and checks it (median vertical offset of 5,430 feature matches on
     Sample 7: 1.34 px, verdict OK; the threshold is 1.5 px);
   - finds hands with MediaPipe in both eyes and triangulates them (palm distance from the two eyes, finger depth
     relative to the palm from the hand model), with bone lengths checked against the take's own median;
   - measures palm speed with head rotation removed using the gyro.

   Sanity check on Sample 7: the measured wrist-to-middle-fingertip length is 182 mm.
2. **Moment picking** (`egoannot/bench/measure.py`): candidates per task type from the analysed frames (5 fps),
   kept only when they are clear-cut (below).
3. **Packaging** (`egoannot/bench/package.py`): one Harbor 0.25 task per moment, plus `manifest.json` with a
   SHA-256 per task.
4. **Validation** (`egoannot/bench/validate.py`): structure and leak checks, grader mutants, Harbor nop and oracle.
5. **Evaluation** (`egoannot/bench/evaluate.py`, `harbor_agents/gemini_vlm.py`): models run as Harbor agents;
   accuracy per task type with 95% intervals, and targeted checks.

## Design decisions

- **Measured, not labelled.** Every answer comes from 3D measurement. The pipeline commit, frame times, the raw
  measurements and the calibration verdict are written into each `task.toml`, so any answer can be traced back.
- **Only clear-cut moments.** A benchmark answer must be right, not likely. A moment becomes a task only if:
  - the take's calibration check passed (otherwise no task is built from the take at all);
  - both eyes placed the hand in every frame used (stereo, not single-eye);
  - the head turned under 30 deg/s around every image (gyro), so images are sharp;
  - the measurement is far from the decision line (palms at least 8 cm apart; grips at least 25 mm apart, each one
    steady within 10 mm over its neighbouring frames; one hand at least 3 times as fast as the other);
  - the neighbouring analysed frames agree, so one noisy frame never makes a task.
- **Balanced answers.** Within a task type, each answer appears equally often (and grip image order is randomised
  half and half), so always giving the same answer, or picking the lower or upper image, scores exactly 50%.
- **Spacing.** Tasks of one type are at least 2 s apart (per hand), so the set is not 20 copies of one moment.
- **Leak-proof packaging.**
  - The agent's container (pinned `ubuntu:24.04`) holds only `/app/frames/*.jpg`: faces blurred (YuNet), no
    EXIF/XMP, neutral file names.
  - The grader runs in a separate pinned `python:3.12-slim` container with no network, and sees only the
    `/app/answer.json` artifact.
  - The canary GUID in every `instruction.md` is stripped by Harbor before the agent reads it.
- **Strict grader.** Standard library only. A missing file, broken JSON, wrong type, a bool where a number is
  expected, or an option that does not exist all score 0. Case and whitespace in a choice answer are forgiven.
- **Repeatable builds.**
  - Selection is seeded by take and task type.
  - Images are re-read from the original videos.
  - Docker images and model downloads are pinned by digest and SHA-256.
  - The official set is built in the Docker image, because Windows and Linux video decoders differ slightly. On the
    same clip the calibration check gave 1.342 px on Windows and 1.343 px in Docker.

## Task types and variation

| Type | What the agent sees | Question | Skill tested | Measured answer |
|---|---|---|---|---|
| depth | 1 image | Which hand is closer to the camera? | metric depth from a monocular view | 3D palm distance, both eyes |
| grip | 2 images | In which image is this hand's thumb-index gap wider? | fine hand-pose comparison across time | 3D thumb-tip to index-tip distance |
| motion | 5 images, 0.2 s apart | Which hand moves more? | motion across frames, ignoring camera motion | palm speed, head rotation removed |

The types differ in input (one image, a pair, a sequence), in skill (depth, pose, motion) and in what has to be
ignored (height in the frame, the camera's own movement).

Each task can also be built with **both lenses** (`--views LR`: the agent gets the left and the right image of each
moment). That gives a paired test of whether models use stereo at all.

**Sample 7, first 3 minutes** (900 analysed frames):

| Type | Candidates | Head steady | Kept |
|---|---|---|---|
| depth | 247 | 225 | 20 (10 left, 10 right) |
| grip | 1,495 | 1,109 | 28 (14 first image, 14 second) |
| motion | 6 | 2 | 0 (both had the same answer, so balancing keeps none) |

The full 78-minute take is the next run. Motion needs it.

## Validation evidence

On the 48 one-lens tasks (and the same again for the 48 two-lens tasks):

| Check | Result |
|---|---|
| `harbor lint` on every task | no findings |
| Structure and leak checks (only the Dockerfile and JPEGs in the agent's context, no metadata, LF scripts, nothing about tests or the solution in the agent's Dockerfile) | 0 problems |
| Grader mutation tests: the measured answer, its upper-case form, every other option or image number, out-of-range numbers, a bool, a missing file, an empty file, broken JSON, no `answer` field, a list | 480 cases, 0 failures |
| Harbor `nop` agent, in Docker | 48/48 tasks reward 0.0 |
| Harbor `oracle` agent, in Docker | 48/48 tasks reward 1.0 |
| Unit tests (`pytest`), including a synthetic take with known answers for every finder, the balance, the spacing and every gate | all pass |

Evidence files: `bench_out/s7/validation.json` and the Harbor job folders in `bench_out/s7_jobs/` (shipped in the
sample-output archive).

## Failure cases and manual decisions

- **Touch and timing tasks rejected.** Both rest on the fingertip-to-surface gap, which compares the fingertip's
  depth with the 75th percentile of the depth in a ring around it.
  - Checked by eye on Sample 7, a hand resting on the knee was measured 10-12 cm "away": past the edge of the leg,
    the ring reached the floor.
  - Capping the gap (10-40 cm for "away", at least -3 cm for "touching") removed the gross cases, but not this one.
  - Both types stay in the code, off by default. They need a reliability signal for the surface first.
- **Blurred frames.** A grip task's image was smeared by a fast head turn, which led to the gyro gate.
- **Timing crossings decided by one frame.** These were excluded: at least two analysed frames must sit on each side
  of a crossing.
- **Handedness verified.** In all 458 frames where both hands were placed in 3D, the pipeline's "left" hand is left
  of its "right" hand in the image.
- No task was edited by hand. Every change above is a rule in code, covered by a test.

## Model evaluation

Run on Dec 6, 2026 through Harbor with our Gemini agent (`harbor_agents/gemini_vlm.py`): one call per task, the
model sees only the instruction and the images. Every task type is balanced, so chance is 50%. Brackets are 95%
Wilson intervals. The full tables, per-task answers and Harbor job logs are in
[`results/model_eval/`](results/model_eval/) (start with `summary.md`).

**This is a first look, not a leaderboard.** Each model had about 25 calls a day on the free API tier, so every run
stopped when its quota ran out, partway through the 48 tasks (the tasks run in name order, so almost all scored
trials are depth tasks). `egoannot bench evaluate --collect` reads a stopped run as far as it got. Trials that hit
the quota are listed as crashed and never counted as right.

| Model | Images | Tasks run | Depth | Grip |
|---|---|---|---|---|
| gemini-robotics-er-2-preview | left lens | 22 / 48 | **95%** (19/20; 76–99) | 1/1 (1 crashed) |
| gemini-3-flash-preview | left lens | 14 / 48 | **75%** (9/12; 47–91), 2 crashed | not reached |
| gemini-3-flash-preview | both lenses | 10 / 48 | **100%** (10/10; 72–100) | not reached |
| gemini-3.8-flash | left lens | 2 / 48 | not scored: the API answered "model overloaded" (503) or rate-limited, 5–9 min per call | |

**What the models got wrong.** On a head-mounted camera the hand lower in the image is often the one further away
(a hand resting on the lap is low in the frame but far from the eyes). We split the depth tasks by whether the
lower hand is the closer one, using the 2D hand positions the pipeline already has:

| Model | Images | Lower hand is closer | Lower hand is further (the trap) | Answered the lower hand |
|---|---|---|---|---|
| gemini-robotics-er-2-preview | left lens | 10/10 | 9/10 | 11 of 20 |
| gemini-3-flash-preview | left lens | 7/7 | **2/5** | 10 of 12 |
| gemini-3-flash-preview | both lenses | 6/6 | **4/4** | 6 of 10 |

- **gemini-3-flash-preview with one image goes by height in the frame.** It answered "left" (the lap hand) on 10 of
  12 depth tasks. All three of its misses are moments where the stereo camera measured the right hand 13–20 cm
  closer (e.g. depth-011: left palm 54 cm, right palm 34 cm).
- **Both lenses fixed it on these moments.** On the same 10 moments, one lens got 8 right and both lenses got 10;
  no task was right only with one lens. That is a small sample (n = 10), so it is a direction worth testing at
  scale, not a result.
- **gemini-robotics-er-2-preview (an embodied-reasoning model) was not fooled by height:** its one depth miss
  (depth-017: right palm 40 cm, left 52.5 cm) is the only one in 20, and its answers were split 11/9.
- **Not measured yet:** grip (one scored trial) and the effect of the gap size on grip. The tasks are ready; they
  need a paid tier or more days of quota.

## Reused components

- **MediaPipe Hand Landmarker** (hands)
- **OpenCV** (fisheye stereo, SGBM)
- **YuNet** (faces)
- **Fast-FoundationStereo**, ONNX (optional touch re-measurement, not used by the default task types)
- **Harbor 0.25** (packaging, running, validation)
- **Docker**
- **pytest**

Models under test: Gemini via its public REST API, called from our Harbor agent. One call per task, no tools, the
model's own default reasoning.

**Tools declared:** the pipeline and this factory were written with Claude Code (Anthropic). No model is involved in
producing any task's answer.

## Assumptions and limits

- Results so far come from one recording (one worker, one machine), so they are a first look, not a leaderboard.
  More takes from the same camera are needed for breadth.
- The unit's own calibration must be present. Only Sample 7 of the available recordings has it.
- Depth is judged by the palm and the margin is 8 cm. Closer calls are excluded on purpose, so the set measures
  clear cases, not resolution limits.
- Footage: frames come from Panoculon/Assetzen recordings. Faces are blurred, and redistribution is subject to their
  terms.
