# Fastener policy stress report (G2): where the scripted policy fails, by root cause

Saturday 28 Nov, evening. Eval only: no policy code was changed. Gap G2 of the gap map (board, comment 7241789283).

## 1. What was run

- **Policy under test:** `origin/sub3-candidate` 66b44a6 (main ce1f7b5 with the #42 safety governor, #43 small parts
  and branch 26 precision/timeouts) + #36 (`perc-rim-bias-rotated`, at ac891b7), with det_real_v3 weights. Every
  failure was then **re-run on `sub4-build` e2f3dfe** (main d0d03f6 + #36@391d177 + #62 flags on: laydown_cap=2,
  through_top_from_seat).
- **Engine:** contestant pack a4979fc (always-on safety box), the official step path (`limits=official`).
- **Scenes:** `configs/fastener_stress_v1`, 135 tasks from `tools/gen_fastener_stress.py`. Each task is a v4 stand-in
  family (`tools/gen_standins.py`: every kit part, every seat type, 1-3 goals, ordered or not, size-only and
  position phrasings, decoys) with one **stress axis** applied. Every task passes the engine's own task validator
  (spawn bounds, 1.05 m reach, fixture clearance, part spacing) and the seated-goal feasibility check.

  | axis | what it does |
  |---|---|
  | baseline | the v4 sampler unchanged (control) |
  | edge_front | goal part pinned at the far +x spawn bound (base x ~ 0.94, the box's front plane is 0.95) |
  | edge_right | goal part pinned at the -y spawn bound (base y ~ -0.55) |
  | edge_reach | goal part at the far corner, just inside the 1.05 m spawn reach |
  | near_fixture | goal part just outside the fixture footprint (engine clearance + its own size) |
  | decoy_adjacent | a same-kind decoy of another size at the minimum gap the validator allows |
  | dense | 3-4 parts of one kind packed at minimum gaps, plus a same-kind clutter pool |
  | pose | every bolt/nut forced standing, leaning or on edge, small jitter |
  | yaw | fixed extreme yaw (bolt axis radial or tangential to the base), no yaw jitter |

  Scene profile: the v4 wide profile (fixture ±6 cm / ±20°, tripods ±2.5 cm / ±2.5°, lighting widened) with up to
  4 touching clutter parts. This is **our** profile, not the organisers'.
- **Runs (Modal, `tools/modal_stress.py`):** camera path seeds 0-3 (540 eps), truth seeds 0-3 (540), truth-planner
  seeds 0-1 (270), a perturbation batch (#20 layer, 75 eps), and the sub4 re-runs of every failure (350 camera,
  114 truth). About 1,900 episodes in total; G2 Modal spend about $30.
- **Per failure** (`tools/stress_report.py`): end reason (protective stop and its limit / step limit / decoy / order),
  truth vs camera outcome on the same seed, planned goals vs engine goals (as kit ids), and the step-0 perception
  error per part (xy, size, pose class, missed, phantom).

**Layer attribution.** A camera failure counts as *control* when the same (task, seed) also fails on truth. It
counts as *planner* when the plan differs from the engine goals while the goal parts were seen with the right size.
It counts as *perception* when truth passes and the camera path fails. *Safety* means a protective stop.

## 2. Headline numbers

| | sub3 + #36 | sub4-build (failures re-run) |
|---|---|---|
| truth, 540 eps | **426/540 (79%)**, 75.3 pts | **499/540 (92%)** |
| camera, 540 eps | **190/540 (35%)**, 34.4 pts | ~230/540 (43%): 40 of 338 re-run failures pass (12 long stragglers stopped) |

Truth passes 95.8 pts on the baseline axis, and sub4 lifts truth on every axis. The camera path stays about 40-50
points below truth on almost every axis: **perception is the gap on these scenes**, as on the 312-episode hidden-like
set (59.9 vs 93.1).

| axis | eps | camera ok | camera pts | truth ok | truth pts | truth ok on sub4 |
|---|---|---|---|---|---|---|
| edge_reach | 60 | 1 | 2.4 | 37 | 58.0 | 43 |
| edge_front | 60 | 1 | 3.1 | 40 | 59.2 | 46 |
| pose | 60 | 13 | 21.1 | 39 | 58.7 | 57 |
| edge_right | 60 | 20 | 33.4 | 36 | 58.8 | 58 |
| dense | 60 | 20 | 34.2 | 52 | 81.2 | 60 |
| near_fixture | 60 | 27 | 42.9 | 52 | 83.1 | 56 |
| yaw | 60 | 33 | 49.9 | 60 | 94.7 | 60 |
| decoy_adjacent | 60 | 34 | 55.0 | 52 | 87.8 | 60 |
| baseline | 60 | 41 | 68.0 | 58 | 95.8 | 59 |

**How plausible each axis is.** edge_front and edge_reach put the part about 8 cm beyond the farthest public spawn
pad. The engine accepts these positions, but a judged scene is unlikely to use them, so the ranking in section 3
excludes them ("plausible region", 420 eps). edge_right, near_fixture, dense, pose, yaw and decoy_adjacent stay
within, or a few cm past, the public pads plus jitter, which RULES allows for 1 of 4 judged reps ("vary more than
the public ranges").

**Step-0 perception per part** (camera, all axes except the edge_front/edge_reach targets; det_real_v3 + #36):

| part, true pose | n | missed | wrong size | wrong pose class | median xy mm | p90 xy mm |
|---|---|---|---|---|---|---|
| bolt lying | 120 | 12% | 2% | 6% | 6.2 | 38.0 |
| bolt standing | 135 | **26%** | 4% | 17% (-> lying) | 9.4 | 40.6 |
| bolt leaning (tilted) | 85 | 2% | 0% | **64%** (-> standing / lying) | 3.1 | 5.7 |
| nut flat | 261 | 11% | 4% | **26%** (-> on_edge) | 4.8 | 37.0 |
| nut on edge | 271 | 17% | 9% | **36%** (-> flat) | 7.4 | 44.9 |
| washer flat | 320 | 14% | 3% | 0% | 4.1 | 21.9 |

**Perturbations** (#20 layer, the 15 baseline tasks, seed 0, n = 15 each, so indicative only): none 12/15 78.1 pts
| noise+jpeg 0.5: 11/15 69.5 | blur 0.5: 10/15 65.3 | friction/mass/CoM 1.0: 9/15 59.0 | tripod extrinsics 0.5:
8/15 53.3 | exposure+colour 0.5: **7/15 45.6**. Lighting/exposure and tripod pose are the sensitive axes; both vary in
the judged eval rep and on the real arm.

## 3. Clusters ranked by points lost (sub3 + #36, camera path)

"pts/ep" = points lost across the sweep divided by its episodes: 420 in the plausible region (edge_front and
edge_reach excluded), 540 in total. "sub4 fixed" = how many of the cluster's failed episodes pass when re-run on
sub4-build's camera path.

| # | cluster | eps | pts/ep plausible (all) | sub4 fixed | owner | cheap? |
|---|---|---|---|---|---|---|
| 1 | **P2 on-edge / flat nut confusion**: on-edge nut missed (incl. next to the fixture), on-edge read as flat (and back), >10 mm | 38 | **7.97** (6.20) | 2/30 | perception (Ian's Claude), G3 detector | medium |
| 2 | **C1 M30 bolt to bore_m30: grasp / lay-down / carry loop** to 1200 steps | 45 | **7.00** (7.15) | 12/41 cam; **42/52 truth** | G1 / teacher (#62 flags in sub4) + perception for the residual | **yes, sub4 has it** |
| 3 | **L1 plan != engine goals** | 27 | **5.46** (4.24) | 2/22 | planner (Alex's agent) | **yes** for the phrasing half |
| 4 | **P5 flat nut / washer missed or >10 mm**, normal region (near fixture, dense, touching clutter) | 25 | **5.27** (4.10) | 3/22 | perception | medium |
| 5 | **P6 step-0 estimate fine, fails later** (re-look, in-hand, seat; mostly nut_pocket) | 22 | 4.63 (3.60) | 6/19 | perception + G1 | no |
| 6 | P7 second goal part wrong (xy / pose / seat) | 23 | 4.60 (3.57) | 3/20 | perception | medium |
| 7 | P4 standing / leaning bolt missed or wrong pose | 19 | 4.12 (3.20) | 2/19 | perception, G3 | medium |
| 8 | P3 size confusion (M20->M24, M30->M24, M30->M36, M16->M20, M33->M16/M20) | 20 | 2.83 (3.34) | 1/15 | perception (+ #17 touch size check) | medium |
| 9 | C2 bolt through washer (washer over the hole never seats, or the bolt never seats) | 18 | 2.05 (2.93) | 5/14 cam; 18/19 truth | G1 (#62 through_top_from_seat, in sub4) | **yes, sub4 has it** |
| 10 | S1 protective stops (7 speed:tcp, 2 plane:right) | 9 | 1.31 (1.49) | 2/8 cam; 6/7 truth | governor (Alex) / G1 | yes |
| 11 | C3 washer pick reported "placed" but never lifted (small washers M12-M20) | 21 | 0.44 (3.67) | 0/20 | G1 / teacher | **yes** |
| 12 | P1 far parts (base x > 0.93) missed by the camera | 68 | 0 (11.13) | 0/57 | G3 detector | no, and low plausibility |

Layers overall (sub3 + #36 camera, 540 eps): perception 19,173 points lost, control 9,006, planner 2,291,
safety 272.

### Cluster details and repros

Repro for any row: `modal run tools/modal_stress.py --state perception --tasks <task> --seeds <seed>` from a checkout
of the policy under test with this PR's tools (or `--state truth`). Engine a4979fc, `RC_WEIGHTS_DIR` = det_real_v3.
Each task's axis and family are in `configs/fastener_stress_v1/index/axes.json`.

**P2 on-edge / flat nuts (perception).** On edge, 17% of nuts are missed and 36% are read as flat. Flat nuts are read
as on edge 26% of the time. The teacher then pushes or grasps the wrong way until the step limit. Fine causes:
on_edge -> flat 13 eps, on-edge missed 11, on-edge next to the fixture missed 6, on-edge > 10 mm 5, flat -> on_edge 3.
Repros: `s1_034_pose s0`, `s1_016_pose s0/s1`, `s1_042_dense s1`, `s1_071_yaw s0`, `s1_004_near_fixture s0/s1/s2`
(on-edge M20 tight against the fixture's -y face), `s1_045_baseline s1`, `s1_063_baseline s1`. Suggested check: the
on-edge test is a centre-height threshold (`detector.py` `is_edge`), so a few mm of triangulated z error flips the
class. A wrist look at step 0 (side view) or an across-corners width check would settle it.

**C1 M30 bolt to its hole (control).** On truth, 45 eps run to 1200 steps with "carry path blocked, turning 0.08 m
higher", re-grasp and lay-down. **sub4-build fixes 42/52 on truth** (laydown_cap=2 and the place_hole back-off fix).
On the camera path only 12/41 are fixed. The residual is repeated `grasp missed` on the M30 after its track drifts
(9-40 mm late in the episode) or is lost, then "placed (own estimate; perception stale)". Repros (sub4 camera
still fails): `s1_020_edge_right s0/s1`, `s1_047_edge_right s0/s1`, `s1_043_pose s1/s3`, `s1_014_decoy_adjacent s0/s3`,
`s1_006_dense s2/s3`, `s1_070_pose s1/s3`.

**L1 planner.** 14 of 270 truth-planner eps fail only on the plan (truth passes). All of them reproduce on true parts:
- *washer over a hole named by mm size gives no goal*: "put the M33 washer flat on top of the 20 mm hole", "centre
  the largest of the three washers on the 20 mm hole" -> note `no destination for '... washer' (over_hole)`
  (`s1_008_yaw s1/s2/s3`, `s1_021_edge_reach s1`, `s1_029_edge_right s1`, `s1_073_edge_front s1`, `s1_124_pose s0`,
  `s1_072_baseline s3`);
- *"the bolt of middle length"* -> M16 (truth M24) (`s1_027_baseline s1`, `s1_038_edge_right s0`,
  `s1_077_decoy_adjacent s1`);
- *a 3-goal sentence drops one goal*: "seat the middle-sized nut", "the smallest of the three nuts"
  (`s1_051_dense s1`, `s1_096_dense s1`, `s1_114_dense s1`);
- *position references*: "the washer closest to the robot" (`s1_099_baseline s1`), "the washer nearer the tray"
  swapped with the other washer's seat (`s1_134_yaw s0`).

The rest of L1 on the camera path is a plan grounded on a mis-perceived part set. Duplicate kit ids give "largest of
the three bolts" -> M16 (`s1_011_edge_right s0/s3`, `s1_043_pose s2`) and the same nut planned twice (`s1_051_dense
s2`, `s1_096_dense s2`, `s1_119_edge_right s2/s3`). That half belongs to perception (sizes) and the planner (never
plan one physical part twice).

**P5 flat nuts / washers (perception).** In the normal region, 11% of flat nuts and 14% of flat washers are missed at
step 0. Misses cluster next to the fixture (y within 2-3 cm of its -y face) and among touching same-kind clutter
(dense). Repros: `s1_076_near_fixture s1`, `s1_090_baseline s0`, `s1_134_yaw s0`, `s1_056_edge_right s3`,
`s1_060_dense s0`, `s1_114_dense s0`, `s1_067_near_fixture s0`. Likely contributors: the `_clean()` merge of
same-shape parts within 2.5 cm (Alex's audit, item c), and fixture-mask occlusion.

**P4 standing / leaning bolts (perception).** 26% of standing bolts are missed at step 0, and 17% are read as lying.
64% of leaning bolts get the wrong class (mostly "standing"). Repros: `s1_041_decoy_adjacent s0/s1/s3`,
`s1_034_pose s1/s3`, `s1_061_pose s2/s3`, `s1_065_edge_right s1`, `s1_017_yaw s1/s2/s3` (lying read as standing).

**P3 size confusion (perception).** Typical swaps are with the neighbouring size: nut M20->M24 (`s1_108_baseline s1`,
`s1_123_dense s0`, `s1_026_yaw s2/s3`), M30->M24 (`s1_113_decoy_adjacent s0/s3`, `s1_086_decoy_adjacent s3`) and
M16->M20 next to the fixture (`s1_013_near_fixture s0/s1`). With a decoy of the neighbouring size, a swap puts the
decoy in the seat, which scores the rep 0. #17's touch size check guards against exactly this.

**C3 small washer reported "placed" but never lifted (control).** M12/M16/M20 washers at the far edge (and one next
to the fixture): the grasp closes on nothing, and the teacher logs "placed (own estimate; perception stale)" after
"no collision-free tray pose". The washer stays 0.2-0.6 m from the tray. On sub4 the ordered-task guard now stops
("ordered: washer_m12 not done, not skipping ahead") instead of breaking the order, but the washer is still never
picked: **0/20 fixed**. A cheap teacher fix: after a washer grasp, confirm the hold by gripper width (or a wrist look)
before the carry, and re-grasp lower or centred on a miss. Repros: `s1_019_edge_front s0/s1`, `s1_028_edge_front
s0/s1`, `s1_039_edge_reach s0-s3`, `s1_010_edge_front s2/s3`, `s1_001_edge_front s1`, `s1_130_near_fixture s1`,
`s1_108_baseline s3`.

**S1 protective stops.** `speed:tcp` 7 (M30 bolt to the tray from the right edge `s1_002_edge_right s0/s3`, a
through-washer carry `s1_106_pose s0`, `s1_014_decoy_adjacent s2`) and `plane:right` 2 (`s1_033_dense s1`, an M30
near the -y bound). sub4 clears 6/7 on truth.

**P1 far parts (low plausibility).** At base x ~ 0.94 a flat washer or nut is a few pixels in one tripod view and is
not visible in the other. det_real_v3 misses 43/43 of these washers. This is a G3 detector item (small, far,
grazing-angle parts) only if hidden scenes really put parts there. Repros: `s1_021_edge_reach s0`,
`s1_030_edge_reach s0/s1`, `s1_010_edge_front s0/s1`, `s1_003_edge_reach s0/s1`, `s1_037_edge_front s0`.

## 4. Hand-off per owner

- **Perception (Ian's Claude; #36 follow-ups):** P2 on-edge/flat nuts (largest single cluster), P5 flat parts next to
  the fixture and in touching clutter, P4 standing/leaning bolt class, P3 neighbour-size swaps, P7 second goal part,
  P6 track loss after step 0 (the camera half of C1). Lighting/exposure is the most sensitive perturbation.
- **Detector retrain (G3, Alex's GPUs):** generator-labelled renders of the P2/P4/P5 scenes:
  `configs/fastener_stress_v1` tasks on the pose, dense and near_fixture axes, wide profile, plus exposure/colour
  augmentation. P1 far parts only if judged scenes are believed to reach x ~ 0.94.
- **Planner (Alex's agent, #40 follow-ups):** L1, the phrasing list above (washer over an mm-named hole, "bolt of
  middle length", 3-goal sentences with "middle-sized" / "smallest of the three", position references), plus a guard
  never to plan one physical part for two goals.
- **Teacher / G1 (teacher-generalise):** C3 confirm the washer hold before the carry; the camera-path residual of C1
  (M30 grasp misses after track drift: re-look before re-grasp); C2 and S1 residuals on the camera path.
- **Safety governor (Alex):** S1 residual: speed:tcp on M30 carries from the -y edge, plane:right with an M30 near
  the -y bound.

## 5. Caveats

- n is small per cluster (6-68 eps). Rankings within ±1 pt/ep are not significant.
- Truth-planner ran on seeds 0-1 only. For seeds 2-3, a camera plan mismatch with correctly perceived goal parts is
  counted as planner.
- Perception error is measured on the first state the policy builds (step 0), matched to the nearest same-kit (else
  same-shape) true part within 6 cm. Later re-looks are not scored per part; P6 lumps them.
- All scenes are our own stand-ins from the public kit, task schema and engine validator, never organiser hidden
  content. The wide profile is our guess at "varies more than the public ranges".

## 6. Reproduce

```
python tools/gen_fastener_stress.py --seed 0 --tasks 135 --out configs/fastener_stress_v1     # the pack (committed)
modal run tools/modal_stress.py --state perception --seeds 0-3 --out cam.json                 # policy checkout + these tools
modal run tools/modal_stress.py --state truth --seeds 0-3 --out truth.json
modal run tools/modal_stress.py --state truth-planner --seeds 0-1 --out tplan.json
modal run tools/modal_stress.py --state perception --only cam.json --out rerun.json           # failures on a new build
modal run tools/modal_stress.py --tasks <ids> --seeds 0 --perturb "blur:0.5;exposure:0.5,color:0.5"
python tools/stress_report.py --cam cam.json --truth truth.json --tplan tplan.json --md clusters.md --json clusters.json
```

**Dependency:** `tools/gen_fastener_stress.py` imports `tools/gen_standins.py` from PR #61 (hidden-standins-v4), and `--profile wide` needs #61's eval-tool flag. The committed pack, `tools/modal_stress.py` (falls back when `_init` has no `profile`) and `tools/stress_report.py` work on main alone. Regenerating the pack needs #61.

`tools/modal_stress.py` sizes itself to the workspace's free containers (`fit_containers`, as in tools/modal_eval.py).
`--perturb` needs a checkout with PR #20's perturbation layer, and refuses to run without it. Run JSONs from this
report are on Tejas's machine under `$RC_STORE/runs/fastener/stress/` (`c3_*` = sub3 + #36, `c4_*` = sub4-build
re-runs).
