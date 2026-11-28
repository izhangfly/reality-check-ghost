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

## 8a. NEW ENGINE (28 Nov, 09:59): status of the port (Ian's Claude, updated 10:55)

The contestant pack was republished as the real-cell engine (`lucasucal/reality-check-contestants` 8eda78f, from
the organiser monorepo d2d6c871). On Ian's Mac it is `$RC_STORE/org/reality-check-contestants` (the default
`RC_ENGINE`); the old pack is kept as `reality-check-contestants-742e99b`. What changed: grey PLA parts, no material
words, ±0.05 rad per step on every joint, base-frame proprio, three goal views, decoys in the public tasks, a cyan
fixture at (0.594, 0.009, −90°) on dark wood, four rooms.

| Piece | State | Where |
|---|---|---|
| Sim adapter + request builder | **ported** (goal views, schema 3, no nudge) | `rc/sim/tabletop_env.py`, `rc/common/types.py` |
| Image size in local tests | **fixed**: was stretched to 640×480 since 26 Nov; now native 640×360 like the judged runner | `ENVELOPE_IMAGE_SIZE` |
| Stand-in pack | **ported**: 26 tasks, new layout, no materials | `configs/fastener_tasks_v3/` (`tools/port_pack_v3.py`) |
| Fixture colours + yaw search | **fixed** (cyan on wood; yaw around −90°): yaw error 86° → 2.7° | `classical/vision.py`, `cell.py` |
| Fixture position | **open**: silhouette fits 14–37 mm. Next: detector seat keypoints from the exact wrist view | `tools/diag_fixture_fit.py`, `tools/diag_fixture_kpts.py` |
| Detector | training `det_real_v1` on 13,973 new-engine images (public 600 scenes + stand-ins 420) | `$RC_STORE/det/real_v1_*`, `$RC_STORE/weights/det_real_v1` |
| Bolt lean face | **fixed**: the face toward world −y at the nominal yaw (local +x in the real cell) | `rc/perception/fastener_source.py` |
| Teacher | **ported, PR #8 merged (41cc0e8), back with Tejas**: truth public seeds 100-111 23/24, policy_errors 0; 26 stand-ins 48/52 (out of time on 3-bolt sorts, light-part grasps) | `rc/oracle/`, `submission/teacher/ghost/` |
| Planner | public pools 25/25 phrasings; engine goals 280/280 (public + 26 stand-ins x 10 seeds) | `rc/planner/fastener_planner.py` |
| Cell selection | `RC_CELL` (real / pack / JSON) else `/weights/perception/cell.json` else **real** (perception and teacher agree) | `classical/cell.py`, `rc/oracle/fastener_geom.py` |

Step-0 part positions on the new engine with native images: 3–10 mm median (vs 50–75 mm stretched).

## 8. Perception handover note for Sam (kept current by Ian's Claude; 03:00)

**What feeds the submission:** `rc/perception/fastener_source.py` (cameras → `FastenerState` for Tejas's teacher),
vendored by `tools/build_teacher_submission.py` into `submission/teacher/ghost/perception/`. It relies on the
hybrid vision in `submission/fastener_v3/vlm_local/classical/`: classical self-calibrated tripods and fixture, plus
the organiser's YOLO-pose detector for part identity, size and keypoints. The cell is config-driven (`cell.py`).

**When it looks:** step 0 (tripods + wrist); on the teacher's `hover` hint (wrist only), then again 8 steps into
the descent; a full tripod refresh every 60 steps (never while holding), after `released`, and whenever a re-look
finds nothing. Wrist re-looks cast the detector's 2D keypoints as rays onto the plane each keypoint must lie in for
the part's pose class: lying-bolt axis height, standing-bolt head (table) and tip (top), leaning-bolt heights from
its tilt, nut and washer mid-plane. Flat nuts and washers get a measured camera-frame bias correction.

**Accuracy vs truth** (`tools/test_fastener_source.py --seeds 0-19 --random-yaw`, 60 goal parts): step 0 26.7 mm →
**3.6 mm median** after the wrist looks (p90 10.5). Flat nut 2.95 mm and yaw ~15°, washer 1.7 mm, lying bolt 5.5 mm,
standing bolt 4.7 mm, leaning bolt 8.7 mm. Goals 39/40 (the miss: an M30 nut read as M20 at step 0).
**Timing** (Mac CPU): full look 0.44 s, wrist look 0.09 s, cached steps ~0 ms; about 10 s of the 90 s budget.

**Open:** lying-bolt along-axis error (the M16 needs ±6 mm); nut yaw (the teacher wants ±20°, we're ~15° median);
step-0 size errors on nuts (cross-check with the goal picture); our own fine-tuned detector (`$RC_STORE/weights/
det_fast_v1`) is no better than the organiser's on this engine (3D test), so the organiser's weights stay for now.

**Kick-off runbook if the engine changes** (grey parts, real cell):
1. Point `RC_ENGINE` at the new pack's `engine/`, then check `rc/sim/tabletop_env.py` resets and renders
   (`python -c "from rc.sim.tabletop_env import TabletopCell; TabletopCell().reset('bolt_to_tray', 0)"`).
2. Cell profile: `RC_CELL=real` (built in, from the organiser's `v3-cell` port), or write `perception/cell.json`
   from the new `assets/cell/cell.json`. `cell.check_home_pose()` warns if the step-0 pose doesn't fit.
3. Measure first: `tools/calib_fastener_vision.py` and `tools/test_fastener_source.py` with the organiser detector.
4. If parts are missed or mis-sized (grey parts): `tools/gen_det_data.py --out $RC_STORE/det/kickoff --scenes 300
   --workers 3` (2–3 min), then `tools/train_det.py --data $RC_STORE/det/kickoff --epochs 6 --batch 8 --workers 2
   --out $RC_STORE/weights/det_kickoff` (about 50 min on the Mac's GPU, alone; minutes on an NVIDIA box). Re-run step 3
   with `RC_WEIGHTS_DIR=$RC_STORE/weights/det_kickoff` and keep whichever is better.
5. Re-measure the camera-frame bias (`--random-yaw` output, `cam_dx/dy`) and update `WRIST_BIAS_M`.
6. Schema v3 sends `goal` as a dict of three images; the vision code already accepts both forms.
7. **Frames:** the teacher reads `FastenerState` in the observation frame (`fastener_geom.TABLE_Z = -0.187` on the
   real cell). Perception converts its output automatically from the cell profile, so the only switch is the cell:
   ship `/weights/perception/cell.json` containing `{"extends": "real"}` (or the measured values from the new
   engine's `assets/cell/cell.json`), and set `TABLE_Z` in `rc/oracle/fastener_geom.py` to the same table height.
