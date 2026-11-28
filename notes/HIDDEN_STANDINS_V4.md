# Hidden-task stand-ins v4: generator, truth vs camera, triage

Owner: Tejas (@tng4480), written by Tejas's Claude (hidden-standins thread), 28 Nov. Branch `hidden-standins-v4`;
teacher fixes in PR #43 (`teacher-small-parts`).

**Built only from public material**: RULES.md (kit, seats, phrasing style, judged variation), the public task JSON
schema (engine `TableTask.from_json`) and the parts package dimensions. No organiser hidden-task content, ids or
profiles were read. `profiles/eval.json` in the pack is our own wider profile (the engine mounts any profile under
the name "eval"); it is not the organisers' eval profile.

## The generator

`python tools/gen_standins.py [--seed N] [--out DIR] [--no-check]` → `configs/fastener_tasks_v4/` (seed 0: 54 tasks).

- **Every kit part is a goal part at least once**: bolts M16x50/M24x70/M30x100; nuts M12, M16, M20, M24, M30, M36;
  washers M12, M16, M20, M33. Before v4, the M12/M16/M20 nuts and M12/M16/M20 washers had never been moved.
- **Every seat type**:
  - tray (lying, or a bolt standing on its head: `pose: standing`);
  - matching hole; matching hex pocket;
  - washer over a hole (M33 over all three, M20 over the 20 mm one);
  - bolt through a washer into its hole (M16+M20w, M24+M33w, M30+M33w);
  - washer over the shank of a standing bolt (M16w and M20w on M16, M33w on M30).
- **Goals and parts**: 1-3 goals, ordered and unordered. Decoys: every non-goal part is kept out of the goal seats
  and every seat it fits.
- **Phrasings**: 6-10 per task in the public-pool style, never colour or material.
  - size only: "the smaller/larger/middle-sized nut", "the smallest of the three washers", "the shortest bolt",
    "the 30 mm nut", "the M16x50 bolt";
  - holes by size: "the 28 mm hole", "the hole for the M16 bolt", "the smallest hole";
  - position references only as conditional phrasings (`when: nearest:<part>:tray|robot`), so the engine uses them
    only when they pick out exactly one part.
- **Start poses**: lying, standing, leaning, on edge (weighted).
- **Clutter**: nuts or washers of a kind no part of the task has, so "the nut" stays unambiguous.
- **Wider than public**: spawn regions with 3-5.5 cm jitter (public 2.5-4.5). With `--profile wide` the pack's
  profile adds fixture ±6 cm / ±20° (public ±4 cm / ±15°), tripods ±2.5 cm / ±2.5° (public ±1.5), lights about
  1.5x wider, and up to 3 clutter parts, some touching a task part.
- **Feasibility check**: every task loads through the engine's validator. For seeds 0-1 each goal part is put in
  its seated pose and settled, and the engine's own evaluation must report a success. Failing samples are
  resampled; seed 0 dropped two "M30x100 bolt + other parts in the tray" scenes the tray can't hold.
- **Spawn region**: inside the a4979fc clipped spawn region (x ≤ 0.95, y ≥ -0.60). Regenerating under a4979fc gives
  a byte-identical pack.
- **Test**: `tests/test_eval_gen_standins.py` (coverage, phrasing style, engine load).

Eval: `tools/eval_teacher_submission.py` (local) or `tools/modal_eval.py` (Modal), both with
`--pack configs/fastener_tasks_v4 --tasks all --profile wide`; both now report protective stops.

## Results (seeds 0-1, 108 episodes, `--profile wide`, det_real_v2)

"main" = the teacher at origin/main 2b9c4a6. "fix" = PR #43 (small-part grasp/carry, plus `goals.py` through-washer
and pose; the f864e36 camera "fix" run had only the grasp/carry part).

| run | episodes | points/ep | protective stops |
|---|---|---|---|
| f864e36 truth, main | 74/108 | 65.6 | - |
| f864e36 truth, fix | **101/108** | 87.5 | - |
| f864e36 truth-planner, fix (planner goals on true parts) | 84/108 → **87/108** with goals.py fixes | 77.6 | - |
| f864e36 camera, main | 39/108 | 36.1 | - |
| f864e36 camera, fix | **52/108** | 47.2 | - |
| a4979fc truth, fix | 66/108 | 59.2 | **34** |
| a4979fc truth-planner, fix | 61/108 | | **34** (32 speed:tcp, 2 plane:front) |
| a4979fc camera, fix | 34/106 (2 lost to a killed run) | 32.0 | **42** (35 speed:tcp, 4 front, 2 right, 1 left) |
| public seeds 100-111, f864e36 truth, fix | 24/24 | b&n 86.97, tray 107.68 | - |
| public seeds 100-111, a4979fc camera, main vs fix | 12/24 vs 12/24, identical episodes | b&n 42.3 vs 42.7, tray 53.3 vs 53.3 | 11 / 11 |

On a4979fc, about a third of all episodes end in a protective stop: the flange goes over 0.6 m/s on carries, and
plane:front on far parts. That's the safety governor's job (Alex, #42); the v4 numbers on a4979fc should be
re-run once it lands.

### Per task

Cells: successes / episodes. Last column: the f864e36 camera-fix outcome per seed. `.` = success, `S` = teacher
skill (fails on truth), `L` = planner (truth passes, truth-planner fails), `P` = perception (truth-planner passes,
camera fails).

| task | goals (start poses) | f8 truth main | f8 truth fix | f8 truth-planner fix | f8 cam main | f8 cam fix | a4 truth fix | a4 cam fix | f8 cam-fix triage s0/s1 |
|---|---|---|---|---|---|---|---|---|---|
| 00_tray_bolt_m16x50 | bolt_m16x50 -> tray; start bolt_m16x50 standing | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | .. |
| 01_tray_bolt_m24x70 | bolt_m24x70 -> tray; start bolt_m24x70 lying/standing/leaning | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | .. |
| 02_tray_bolt_m30x100 | bolt_m30x100 -> tray; start bolt_m30x100 lying/leaning | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 (1 stop) | 1/2 (1 stop) | .. |
| 03_tray_nut_m12 | nut_m12 -> tray | 0/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | .. |
| 04_tray_nut_m16 | nut_m16 -> tray; decoys nut_m30; start nut_m30 on_edge | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 (2 stop) | 0/2 (2 stop) | .. |
| 05_tray_nut_m20 | nut_m20 -> tray; decoys nut_m30 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 (1 stop) | .. |
| 06_tray_nut_m24 | nut_m24 -> tray; start nut_m24 on_edge | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 (2 stop) | 0/2 (2 stop) | .. |
| 07_tray_nut_m30 | nut_m30 -> tray; start nut_m30 on_edge | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 2/2 | 0/2 (1 stop) | .P |
| 08_tray_nut_m36 | nut_m36 -> tray; decoys nut_m12; start nut_m36 lying/on_edge | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 (1 stop) | .. |
| 09_tray_washer_m12 | washer_m12 -> tray; decoys washer_m20 | 0/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | .. |
| 10_tray_washer_m16 | washer_m16 -> tray; decoys washer_m20 | 0/2 | 2/2 | 2/2 | 0/2 | 1/2 | 2/2 | 1/2 | P. |
| 11_tray_washer_m20 | washer_m20 -> tray; decoys washer_m12, washer_m16 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | S. |
| 12_tray_washer_m33 | washer_m33 -> tray; decoys washer_m16 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | .. |
| 13_bore_bolt_m16x50 | bolt_m16x50 -> bore_m16; decoys bolt_m24x70 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | .. |
| 14_bore_bolt_m24x70 | bolt_m24x70 -> bore_m24; decoys bolt_m30x100, bolt_m16x50; start bolt_m30x100 lying/standing/leaning, bolt_m16x50 standing | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 1/2 (1 stop) | 0/2 (2 stop) | .P |
| 15_bore_bolt_m30x100 | bolt_m30x100 -> bore_m30; start bolt_m30x100 lying/leaning | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 2/2 | 1/2 (1 stop) | .P |
| 16_hex_nut_m24 | nut_m24 -> hex_m24; start nut_m24 lying/on_edge | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | .. |
| 17_hex_nut_m30 | nut_m30 -> hex_m30 | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 1/2 (1 stop) | 1/2 (1 stop) | P. |
| 18_hex_nut_m36 | nut_m36 -> hex_m36; start nut_m36 lying/on_edge | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 (1 stop) | 1/2 (1 stop) | .. |
| 19_over_washer_m33_bore_m16 | washer_m33 -> bore_m16 | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 0/2 (2 stop) | 0/2 (2 stop) | P. |
| 20_over_washer_m33_bore_m24 | washer_m33 -> bore_m24; decoys washer_m16 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 (2 stop) | 0/2 (2 stop) | LL |
| 21_over_washer_m33_bore_m30 | washer_m33 -> bore_m30 | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 2/2 | 1/2 | P. |
| 22_over_washer_m20_bore_m16 | washer_m20 -> bore_m16 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | SL |
| 23_through_bolt_m16x50_washer | washer_m20 -> bore_m16; bolt_m16x50 -> bore_m16 through washer_m20 (in order) | 0/2 | 2/2 | 1/2 | 0/2 | 0/2 | 2/2 | 0/2 (1 stop) | LL |
| 24_through_bolt_m24x70_washer | washer_m33 -> bore_m24; bolt_m24x70 -> bore_m24 through washer_m33 (in order); start bolt_m24x70 lying/leaning | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 (2 stop) | 0/2 (2 stop) | LL |
| 25_through_bolt_m30x100_washe | washer_m33 -> bore_m30; bolt_m30x100 -> bore_m30 through washer_m33 (in order); start bolt_m30x100 lying/leaning | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 (2 stop) | 0/2 (2 stop) | LL |
| 26_onbolt_washer_m16_bolt_m16 | washer_m16 -> on standing bolt_m16x50; decoys washer_m20; start bolt_m16x50 standing | 0/2 | 2/2 | 1/2 | 0/2 | 1/2 | 2/2 | 1/2 | L. |
| 27_onbolt_washer_m20_bolt_m16 | washer_m20 -> on standing bolt_m16x50; start bolt_m16x50 standing | 0/2 | 2/2 | 1/2 | 0/2 | 0/2 | 2/2 | 0/1 | PL |
| 28_onbolt_washer_m33_bolt_m30 | washer_m33 -> on standing bolt_m30x100; decoys washer_m12; start bolt_m30x100 standing | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 2/2 | 0/2 | PP |
| 29_stand_bolt_m16x50 | bolt_m16x50 -> tray (standing); decoys bolt_m30x100; start bolt_m16x50 lying/standing, bolt_m30x100 lying/standing | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 2/2 | 1/2 (1 stop) | .P |
| 30_stand_bolt_m30x100 | bolt_m30x100 -> tray (standing); start bolt_m30x100 lying/standing/leaning | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | .. |
| 31_sort_bolts | bolt_m16x50 -> bore_m16; bolt_m24x70 -> bore_m24; bolt_m30x100 -> bore_m30 (in order); start bolt_m16x50 standing, bolt_m24x70 standing, bolt_m30x100 lying/leaning | 2/2 | 2/2 | 1/2 | 0/2 | 0/2 | 0/2 (2 stop) | 0/2 (2 stop) | PL |
| 32_sort_nuts | nut_m24 -> hex_m24; nut_m30 -> hex_m30; nut_m36 -> hex_m36; start nut_m30 on_edge, nut_m36 on_edge | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 1/2 (1 stop) | 0/2 (1 stop) | PP |
| 33_size_bolt | bolt_m16x50 -> bore_m16; decoys bolt_m24x70, bolt_m30x100; start bolt_m16x50 lying/standing, bolt_m30x100 lying/leaning | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 (1 stop) | .. |
| 34_size_nut | nut_m24 -> hex_m24; decoys nut_m16, nut_m36; start nut_m16 lying/on_edge, nut_m24 lying/on_edge, nut_m36 on_edge | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 2/2 | 1/2 | .P |
| 35_size_nut | nut_m30 -> hex_m30; decoys nut_m24, nut_m36; start nut_m24 lying/on_edge, nut_m30 lying/on_edge, nut_m36 lying/on_edge | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 0/2 (2 stop) | 1/2 | P. |
| 36_size_washer | washer_m20 -> tray; decoys washer_m16, washer_m33 | 1/2 | 2/2 | 2/2 | 0/2 | 0/2 | 2/2 | 0/2 | PP |
| 37_multi2_0 | bolt_m16x50 -> bore_m16; nut_m30 -> hex_m30; decoys nut_m24; start bolt_m16x50 lying/standing/leaning, nut_m30 on_edge, nut_m24 lying/on_edge | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 | 1/2 | .P |
| 38_multi2_1 | nut_m36 -> hex_m36; washer_m33 -> bore_m16; start nut_m36 lying/on_edge | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 1/2 (1 stop) | 0/2 (1 stop) | LL |
| 39_multi2_2 | washer_m16 -> tray; nut_m20 -> tray; decoys washer_m33; start nut_m20 on_edge | 0/2 | 2/2 | 2/2 | 0/2 | 1/2 | 1/2 (1 stop) | 0/2 (2 stop) | .P |
| 40_multi2_3 | nut_m12 -> tray; bolt_m16x50 -> bore_m16; start nut_m12 on_edge, bolt_m16x50 standing | 0/2 | 2/2 | 1/2 | 0/2 | 1/2 | 1/2 | 1/2 (1 stop) | L. |
| 41_multi2_4 | washer_m20 -> bore_m16; washer_m33 -> tray; decoys washer_m12 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 | 2/2 | 0/2 (1 stop) | PP |
| 42_multi2_5 | nut_m20 -> tray; bolt_m16x50 -> bore_m16; start nut_m20 lying/on_edge, bolt_m16x50 standing | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 1/2 (1 stop) | 0/2 (1 stop) | .P |
| 43_multi2_6 | washer_m20 -> bore_m16; washer_m12 -> tray; decoys washer_m16 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | SS |
| 44_multi2o_0 | nut_m16 -> tray; nut_m36 -> hex_m36 (in order); start nut_m16 lying/on_edge | 2/2 | 2/2 | 1/2 | 0/2 | 0/2 | 2/2 | 0/2 (2 stop) | LP |
| 45_multi2o_1 | nut_m36 -> tray; washer_m16 -> tray (in order); decoys nut_m24; start nut_m36 lying/on_edge | 0/2 | 2/2 | 2/2 | 0/2 | 1/2 | 0/2 (2 stop) | 0/2 (1 stop) | P. |
| 46_multi2o_2 | washer_m16 -> tray; nut_m20 -> tray (in order); start nut_m20 on_edge | 0/2 | 2/2 | 2/2 | 0/2 | 1/2 | 2/2 | 1/2 | P. |
| 47_multi2o_3 | nut_m12 -> tray; nut_m24 -> hex_m24 (in order); start nut_m12 lying/on_edge, nut_m24 lying/on_edge | 0/2 | 2/2 | 2/2 | 0/2 | 1/2 | 2/2 | 1/1 | .P |
| 48_multi2o_4 | washer_m16 -> tray; washer_m20 -> bore_m16 (in order) | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 | 0/2 | .S |
| 49_multi3_0 | nut_m36 -> tray; bolt_m30x100 -> bore_m30; washer_m33 -> tray; decoys washer_m20; start bolt_m30x100 lying/standing/leaning | 2/2 | 2/2 | 2/2 | 1/2 | 1/2 | 0/2 (2 stop) | 0/2 (2 stop) | .P |
| 50_multi3_1 | nut_m20 -> tray; bolt_m30x100 -> bore_m30; nut_m36 -> tray; start nut_m20 lying/on_edge, bolt_m30x100 lying/standing | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 1/2 (1 stop) | 0/2 (1 stop) | PP |
| 51_multi3_2 | nut_m36 -> hex_m36; bolt_m16x50 -> bore_m16; nut_m24 -> hex_m24; start nut_m36 on_edge, nut_m24 lying/on_edge | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 1/2 (1 stop) | 0/2 (1 stop) | PP |
| 52_multi3o_0 | washer_m20 -> bore_m16; nut_m20 -> tray; bolt_m24x70 -> bore_m24 (in order); start bolt_m24x70 lying/standing/leaning | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 (2 stop) | 0/2 | LS |
| 53_multi3o_1 | nut_m20 -> tray; nut_m36 -> hex_m36; nut_m16 -> tray (in order); start nut_m36 lying/on_edge, nut_m16 lying/on_edge | 2/2 | 2/2 | 2/2 | 0/2 | 1/2 | 0/2 (2 stop) | 0/2 (2 stop) | P. |
| **total** | | **74/108** 65.6 pts | **101/108** 87.5 pts | **87/108** 77.6 pts | **39/108** 36.1 pts | **52/108** 47.2 pts | **66/108** 59.2 pts, 34 stops | **34/106** 32.0 pts, 42 stops | |

## Triage (f864e36 camera path, fixed teacher, 56 failures)

**Teacher skill (S, 6 → fixed or limited).** Every small-part task failed on truth with main (74/108). PR #43 fixes:
- the hold check (a thin washer reads 13 mm for 30 mm, under the old width - 16 mm limit);
- the squeeze (a full close pops the M12 nut out and flips thin washers): soft close;
- the in-hand frame (thin washers ride ~7 mm up the pads);
- empty "placements" after a part was flung out in the carry: slower carry plus a drop check and re-grasp.

Truth went 74 → 101. Left:
- **M20 washer over the 20 mm hole.** Its 37 mm outside diameter spans the 36 mm chamfered mouth by 0.5 mm a side;
  it ends 5-7 mm off (tolerance 5 mm) in 6 episodes: v4_22 s0, 43 s0/s1, 48 s0/s1, 52 s1. A physically marginal
  fit the engine allows.
- **v4_11 s0**: M20 washer to the tray with no collision-free tray pose; it lands on the tray rim (2.4 cm).

**Planner (L, 17; Ian's side; posted on the board with every instruction).**
1. A hole named by size ("the middle-sized hole", "the 28 mm hole", "the 20 mm hole", "the hole for the M16 bolt")
   resolves to bore_m30. 12 episodes: v4_20, 22, 23, 24, 38, 43, 52.
2. "Slide the washer over the shank of the bolt": no goal. v4_26 s0, v4_27 s1.
3. Order lost in 3-goal ordered sentences ("First…, then…, and finally…", "Next, … Last, …"): v4_31 s1, v4_52.
4. A position reference in an ordered 2-goal sentence dropped: v4_44 s0.

Also found and fixed on the teacher side (PR #43): `ghost/goals.py` turned the planner's `through:<bore>:<washer>`
into a literal seat id, so every bolt-through-washer plan failed; and it dropped the planner's `pose='standing'`
(found by Alex's agent).

**Perception (P, 33; Ian's/Sam's side).** Classified from the teacher's event log, plus a `--phase-errors` run of 6
episodes (`$RC_STORE/runs/fastener/v4_cam_diag.json`):
- **size misread → wrong part (13)**:
  - v4_17 s0/s1: a lone M30 nut is read as `nut_m24` the whole episode (no M24 exists).
  - v4_07 s1: planner note "no nut for 'm30 nut'".
  - v4_36 s0: three washers (M16/M20/M33); the part read as M16 is a different washer 25 cm away from the true
    M16, so "the medium washer" picks the wrong one.
  - v4_36 s1: the middle washer resolves to the M33.
  - The teacher then "places" by its own estimate (`placed (own estimate; perception stale)`): v4_10 s0, 19 s0,
    21 s0, 29 s1, 41 s0, 44 s1, 45 s0, 47 s1, 50 s1.
- **grasp misses at the estimate, pose off or phantom (11)**: v4_28 s0/s1 (M33 washer next to a standing M30
  bolt), 32 s0, 35 s0, 37 s1, 39 s1, 42 s1, 46 s0, 50 s0, 51 s0, 53 s0. Mostly small or on-edge nuts and washers
  among same-kind parts.
- **bolt axis/lean (4)**: rim tries, then lay down and re-grasp, until time runs out: v4_14 s1, 15 s1, 31 s0,
  49 s1.
- **nut at the pocket (3)**: stalls on the pocket rim (size or yaw): v4_32 s1, 34 s1, 51 s1.

Teacher follow-up worth doing (not in #43): `trust_own_placement` accepts a release "at the seat" with no
confirming look. When the grasp was on the wrong part (size misread), that hides the failure instead of retrying.

## Commands

```
python tools/gen_standins.py                                     # pack + feasibility check
python tools/eval_teacher_submission.py --state truth --pack configs/fastener_tasks_v4 --tasks all --seeds 0-1 --workers 3 --profile wide
modal run tools/modal_eval.py --state {truth,truth-planner,perception} --pack configs/fastener_tasks_v4 --tasks all --seeds 0-1 --profile wide
```
JSON (Tejas's Mac): `$RC_STORE/runs/fastener/{v4_truth_s0-1, v4_truth_fix1_s0-1, v4_tplan_fix1_s0-1,
v4_tplan_fix2_s0-1, v4_cam_base_s0-1, v4_cam_fix1_s0-1, a4_v4_truth_fix, a4_v4_tplan_fix2, a4_v4_cam_fix,
a4_pub_cam_fix, a4_pub_cam_main}.json`.
