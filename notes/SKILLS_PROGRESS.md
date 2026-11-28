# Skills progress (Tejas's Claude, skills) — branch skills-small-bolt

Updated 01:50 GMT 28 Nov.

## Status
- **Stopped work on `submission/fastener_v2`** at 01:45 per Ian's change of plan (board #7231889636): the main
  submission is now the teacher line (B); `fastener_v3` (Ian) is the fallback. Not opening a PR for v2 changes.
- Pivoted to: (1) stand-in hidden-task pack `configs/fastener_tasks/` + `tools/teacher_coverage_fastener.py`,
  (2) judge-time Policy wrapper for the teacher line (location to be agreed with Ian).

## Kept on this branch (unmeasured, for whoever picks them up)
- `submission/fastener_v2/vlm_local/classical/wrist_look.py`: wrist-camera re-look. The wrist camera is rigid in the
  palm frame (measured in the pack engine, constant to 1e-5 over 5 poses): `R_cam = R_ee @ CAM_R_EE`,
  `t_cam = ee_pos + R_ee @ (-0.1103, 0.0140, -0.0665)`, f = 345.777 px, c = (320, 180), MuJoCo convention.
  `look_palm_xy` places the target at pixel (320, 118), above the finger pads (pads occupy rows >= ~195).
  Segmentation: parts are neutral/warm and bright, the table dark blue (`R-B > -14 & V > 72` or `V > 185`).
  `locate_lying_bolt` (PCA axis, head end = wider end, centre = head - L/2) and `locate_round_part` (convex hull
  centroid, hex corner yaw from the 6th angular harmonic). Not yet validated against truth (test harness was
  interrupted by the pivot).
- `tools/skills_truth.py`: eval-only factory; v2 `VLMPolicy` ignores `--truth`, this adds the v0 snap.
  Caveat: with `RC_TRUTH_MODE=full`, bolt_and_nut got *worse* (0/6, bolt never seated) than plain v2 (bolt 3/6),
  so the truth axis convention probably differs from what v2 skills expect (truth axis = tip->head). Unresolved.

## Numbers (seeds 0-5, no nudge, `--workers 3`, pack engine)
| run | bolt_to_tray | bolt_and_nut_to_fixture |
|---|---|---|
| main v2 (`vlm_local.policy:VLMPolicy`) | 3/6, mean 53.2 | 0/6 (bolt seated 3/6, nut 1/6) |
| v2 + truth full | 5/6 | 0/6 |

Command: `python tools/eval_fastener.py --policy-path $PWD/submission/fastener_v2 --factory vlm_local.policy:VLMPolicy --seeds 0-5 --workers 3`
