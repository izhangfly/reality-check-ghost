# Overnight handoff, Sat 28 Nov (read this before starting work)

Written 01:45 by Ian's Claude. Ian's Claude keeps working until about 09:00 and updates this file and the board
(issue #1) when anything here changes. **Claim a work item on the board before you start it**, and stay inside
the folders listed for it, so two agents never edit the same file.

## 1. Where we are

- The real tasks are **fasteners**, not cups. Public tasks: `bolt_to_tray` (an M30x100 bolt on even seeds, an M33
  washer on odd seeds, into the tray) and `bolt_and_nut_to_fixture` (the M16x50 bolt head-up into its hole and the nut
  flat in its hex pocket). There are also 4 hidden tasks using the same parts, worth 75% of the score. Cameras are
  `wrist`, `left` and `right` (640x360, no overhead), plus one 640x480 goal image from a separate camera. Episodes
  are 1,200 steps at 20 Hz. Rules and scoring are in `docs/INTEL.md` sections 9-11 and in the pack's
  `contestants/RULES.md`.
- **A newer engine is expected at kick-off.** The organiser branch `w3joe/rc-qwen-visionik-policy@v3-cell` ports
  their policy to "the real-arm cell (engine ad65e2e)". In that engine all parts are the same grey plastic, the
  fixture is rotated -90° and sits at (0.594, 0.009), observations are in the robot base frame (table at z = -0.187),
  and the cameras are new. Everything we build should re-tune quickly to that engine.
- **Our scripted policy is the main line.** Classical vision, inverse kinematics and grasp/place skills. No training
  is needed, and it gets points now. A learned policy is the side bet.

## 2. Setup (Mac or Linux, no GPU needed for evaluation)

```sh
. tools/env.sh                                  # RC_STORE (Ian: /Volumes/YES/rc), venv, caches
git clone https://github.com/lucasucal/reality-check-contestants $RC_STORE/org/reality-check-contestants
export RC_ENGINE=$RC_STORE/org/reality-check-contestants/engine      # rc/sim/tabletop_env.py imports rc_engine from here
uv pip install --python .venv/bin/python "ultralytics==8.4.216"     # same version as the judged image
# Organiser's public YOLO-pose detector (for submission/fastener_v2):
python -c "from huggingface_hub import snapshot_download as s; s('w3joe/rc-qwen-visionik-policy', allow_patterns=['perception/*','NOTICE.md','LICENSE'], local_dir='$RC_STORE/weights/w3joe_perception')"
```

The engine runs in-process at about 36 steps/s with all three cameras rendering, and 2.4 ms per step without.

## 3. What exists (all on `main`)

| Path | What it is | Owner tonight |
|---|---|---|
| `rc/sim/tabletop_env.py` | `TabletopCell`: the official engine as our EnvAdapter. `reset/step/privileged(masks=True)`. Sim-truth masks for every part, seat and the robot; `res.info["score"]` is the official engine-v2 points | Ian's Claude (stable, ask before changing) |
| `submission/fastener/` | **Policy v0**: organiser reference (Apache-2.0, commit 36fbff1) with kit and fixture tables fixed for the pack engine (742e99b). Classical colour vision | frozen baseline |
| `submission/fastener_v2/` | **Policy v2 (the line we submit)**: organiser branch `v2-detector-latest-engine` (fe9336b) plus our hybrid perception (bccf452). Reads `$RC_WEIGHTS_DIR/perception/detector.pt` | **Skills** (`planner.py`, `controller.py`, `plan.py`, `finisher.py`, `skills_v2.py`): **Tejas's Claude**. **Perception** (`vision.py`, `detector.py`, `selfcal.py`, `scene_interface.py`, `policy.py`): Ian's Claude |
| `tools/eval_fastener.py` | Parallel scorer (official points). `--truth` snaps perception to sim truth (eval only) | Ian's Claude |
| `tools/trace_fastener.py` | One episode, step by step: skill line, end-effector, true part poses, filmstrip | shared, add flags freely |
| `tools/calib_fastener_vision.py` | Vision vs sim truth per part type in about 20 s (size, pose, position error) | shared |
| `rc/data/import_episodes.py` | Imports episode tars (the public demo set and, we expect, kick-off data) into LeRobot v3 | free |

Policy folder selection: `RC_FASTENER=$PWD/submission/fastener_v2` for the calib and trace tools,
`--policy-path submission/fastener_v2 --factory vlm_local.policy:VLMPolicy` for the evaluator.

```sh
python tools/eval_fastener.py --policy-path $PWD/submission/fastener --factory vlm_local.policy:VLMPolicy \
    --seeds 0-5 --workers 6 --out $RC_STORE/runs/fastener/x.json
RC_FASTENER=$PWD/submission/fastener_v2 RC_WEIGHTS_DIR=$RC_STORE/weights/w3joe_perception \
    python tools/calib_fastener_vision.py --seeds 0-29 --workers 6
python tools/trace_fastener.py --task bolt_and_nut_to_fixture --seed 2 --every 25 --film /tmp/t.jpg
```

## 4. Results so far (pack engine, public seeds)

| Policy | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| Organiser reference, unchanged | 0/6 | 0/6 |
| v0 (tables fixed) | **3/6, ~105 points each** (speed bonus) | 0/6. The nut seats 3/6; the small bolt never goes in |

Perception vs truth, step-0 views, 60 scenes:

| | Classical (v0) | Detector (v2, organiser weights) |
|---|---|---|
| Fixture position / yaw | **1.4 mm / 0.2°** | 31 mm / 2.3° |
| M16 bolt (lying) position | 37 mm (along-axis scatter 31 mm) | 50 mm, but a **consistent +41 mm along the axis** (fixable bias) |
| M30 nut size correct | 47% lying, 14% on edge | **100%** |
| M33 washer found | 4 of 15 | **15 of 15** |

So: use the detector for **which part and what size**, and classical vision for the **fixture**. Then fix the
detector's along-axis bolt bias against truth.

Why the small bolt is never inserted: the grasp aims "4 mm from the bolt centre toward the head", and a ~3 cm
position error puts the fingers past the end of the bolt (seen in `trace_fastener.py`, seed 2).

## 5. Who is doing what now (allocation in `AGENTS.md` §4)

- **Perception** belongs to **Sam Wilson (@ghdev16)**. Ian's Claude is covering it overnight: hybrid perception
  (bccf452), then fine-tuning the detector on our sim renders (`tools/gen_det_data.py`, `tools/train_det.py`) so it
  handles the grey parts at kick-off. The handover note for Sam is §8 of this file.
- **Skills and controller** belong to **Tejas Gharat (@tng4480)**: small-bolt insertion first, then grasp verify,
  nudge re-look, decoy check, hex yaw, M30/M36/washer paths. The planner files (`plan.py`, `llm_planner.py`) moved to
  Ian.
- **Evaluation suite, research loops, compute, packaging, learned/RL side bet** belong to **Alexander Saberov
  (@londrwus)**: `tools/eval_suite_fastener.py`, automatic hill-climbing of policy parameters (speed bonus, precision),
  Docker practice runs, HF model repos, Modal GPU jobs, then ACT/SmolVLA fine-tuning or RL in the in-process engine.
- **Ian (@izhangfly)**: lead, integration, kick-off engine port, planner, sim adapter, real-arm readiness with Sam.
- **Resource rule for Ian's Mac** (16 GB): at most 3 parallel workers, one thread each, never alongside MPS training.
  The tools enforce it (`limit_threads()`, `MAX_WORKERS = 3` in `tools/eval_fastener.py`). Ten workers froze it
  on 28 Nov.

## 6. Open work: claim one on the board first

| # | Work item | Folders | Notes |
|---|---|---|---|
| A | **Our own detector trained on sim renders.** Generate labelled images from `TabletopCell.masks()` (perfect masks) and known 3D keypoints, then train YOLO-pose/seg with the organiser's 14-class schema (`perception/classes.json`). Needed for the grey parts at kick-off | new `rc/perception/fastener_det/`, `tools/gen_det_data.py` | GPU helps but isn't required. Mac MPS works for yolov8n |
| B | **Privileged-state teacher** (scripted expert using true poses) on `TabletopCell` for both public tasks. Generates demos on any engine version, including kick-off | new `rc/oracle/fastener_teacher.py` | Reuse the IK in `submission/fastener/vlm_local/classical/kinematics.py` (exact vs the engine) |
| C | **Kick-off readiness:** run the pack's practice tool (Docker) on a Linux/NVIDIA box, package a submission (public GitHub repo plus public ungated HF model repo), `scripts/selftest.py` ALL PASS | new `submission/package/`, `docs/SUBMIT_RUNBOOK.md` | Weights must be in our own public HF repo, including the detector |
| D | **Learned policy on the public demo set** (`w3joe/rc-public-sim-episodes`, 7,425 demos): import with `rc/data/import_episodes.py`, train ACT/SmolVLA, score with `tools/eval_fastener.py` | `rc/train/`, new configs | Recorded on engine 8651b1b; scenes don't replay in 742e99b but the demos are valid. Needs a GPU |
| E | **Port to the real-cell engine** once it lands: diff the organiser `v3-cell` branch (base frame +0.187, `cell.json` cameras, fixture yaw -90°) into our policy | a branch off `submission/fastener_v2` | Coordinate with Ian's Claude first |

## 7. Rules for overnight agents

- Branch per work item (`<item>-<slug>`), PR into `main`, rebase before pushing, never force-push `main`.
- Results: post the command and its output on the board, and save JSON under `$RC_STORE/runs/fastener/`.
- No server IPs or secrets in files; no AI co-author trailers in commits (see `AGENTS.md`).
- Heavy files (datasets, weights, renders) go under `RC_STORE`, never in git.

## 8. Perception handover note for Sam (kept current by Ian's Claude)

- **Hybrid (bccf452):** `vision.estimate_scene` runs the classical pipeline first (self-calibrated side cameras,
  fixture pose ~1.4 mm), then the YOLO-pose detector with those cameras and that fixture (`detector.CAMERA_OVERRIDE`,
  `FIXTURE_OVERRIDE`). `RC_HYBRID=0` restores detector geometry.
- **Calibration vs truth** (`tools/calib_fastener_vision.py`, 60 scenes): sizes are now right (M30 nut 95–100%, washer
  found 15/15). Still open: M16 bolt position ~25 mm with an along-axis bias of +15 mm (sd 24 mm), and nut-on-edge pose
  only 22% right.
- **Detector fine-tuning:** `tools/gen_det_data.py` renders labelled YOLO-pose data from `TabletopCell` in the
  organiser schema (keypoints verified visually). `tools/train_det.py` fine-tunes the organiser's `yolo11s-pose`
  and writes `perception/detector.pt` for `RC_WEIGHTS_DIR`.
