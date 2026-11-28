# Real-arm final: what changes, what can break, what to check (Ian + Sam)

The top 3 teams by simulation score run their best submission **unchanged** on the real UR12e, once per public task
(`contestants/RULES.md`, "Real-arm final"). Ranking is the mean real-arm score; simulation score breaks ties. So the
submission we pick for the leaderboard is also the one that meets real cameras, real parts and a real goal photo.

## What differs from the simulator

| | Simulator | Real cell | Our exposure |
|---|---|---|---|
| Images | MuJoCo renders | Orbbec Gemini cameras: noise, exposure, blur, real lighting | **High.** The YOLO-pose detector is trained on renders only. The classical fixture pipeline thresholds colours |
| Goal image | Render of the finished scene | **A photo of the finished real scene** | Medium. The planner reads the instruction, not the goal image, so only perception's optional goal checks see it |
| Parts | Materials with colours (pack engine); grey in the real-cell engine | 3D-printed copies, "can differ in mass and look" | Medium. Size is read from shape and scale, never from colour; material words in instructions may not match |
| Cameras | Nominal poses ± jitter, known FOV | `cell.json` poses (the real-cell engine reproduces them) | Low if the real-cell profile is right (`perception/cell.json`) |
| Arm | Engine limits, ideal tracking | `servoj` at 20 Hz through ROS 2 | Low. Joint deltas are tracked closely; the teacher's command tracker already models the limits |
| Gripper | Simulated 2F-140 | Real 2F-140: slower, compliant pads | Medium. Grasp checks read the gripper opening; calibration (`ghost/calib.json`) is from the engine |
| Timing | Deterministic | Real latency; same 90 s `/act` budget per repetition | Low. ~10 ms per step, ~10 s of perception per episode |

## Most likely failure points, in order

1. **Detector on real photos.** Missed or mis-sized parts break everything downstream. Mitigations, in order of cost:
   (a) heavy photometric augmentation in `tools/train_det.py` (HSV, blur, noise; already partly on);
   (b) fall back to the classical pipeline's parts when the detector finds none (the hybrid already runs both);
   (c) SAM 3 masks for real images (allowed: the SAM License permits redistribution with the licence file), with
   size and pose measured geometrically from the masks.
2. **Fixture localisation from real tripod images.** Classical thresholds may not match printed-plastic colours.
   Check on the first real photos we get; the detector's fixture keypoints are the backup.
3. **Grasp verification thresholds** tuned on the simulated gripper. Re-measure `ghost/calib.json` against the real
   gripper if the organisers allow a dry run; otherwise widen the grasp-check bands.
4. **Material words** ("the brass bolt") with grey printed parts: the planner falls back to size and position words,
   then to the most confident candidate.

## What to do as soon as real images exist

Ask the organisers for (or photograph) one frame per camera of the real cell, and the goal photo format. Then:
1. Run the detector on the real frames: `python -c "from vlm_local.classical import detector as D; ..."` (see
   `tools/test_fastener_source.py` for the call) and look at boxes and keypoints.
2. Run `vision._estimate_scene_classical` on them: fixture pose plausible? Seats project onto the holes?
3. If either fails, choose the mitigation above before the cutoff (Sunday 12:30), because the real-arm run uses the
   submission unchanged.

## Choosing the submission for the final

The leaderboard counts our best simulation score, and the same submission goes to the real arm. If two candidates
score within ~2 points in simulation, prefer the one with fewer learned pieces between camera and action (a more
robust detector, the classical fallback on), not the higher simulation score.
