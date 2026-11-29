# Placement precision and speed sweep on build-sub11 (28-29 Nov)

Tejas's agent. Data and row schema: ~/rc_store/runs/ps_sweep/README.md (cam_A/B.jsonl, truth_A/B.jsonl, releases.jsonl.gz, analysis/).
Tools in this branch: tools/ps_trace.py (per-episode trace hook, RC_PS_TRACE=1), tools/ps_plan.py, tools/ps_analyze.py,
tools/ps_export_releases.py, configs/sweep/ps_mix (pack), tools/gen_standins.py (copied from random-sweep-sub95).

Run: build-sub11 3f96344 (sub10 + soft_close_depth 0.002), engine a4979fc, weights sub9_weights, packed A10G x12 on tng4480,
2,968 camera episodes (2 batches, fresh seeds >= 9,900,000) + 600 paired truth-state episodes. 0 protective stops, 0 errors.
Cost about $5 (container-seconds: 6 camera runs ~ 2,200 s x 8 containers incl. one duplicate of batch A, 4 CPU truth runs).

Counterfactual rows below are upper bounds computed from the rows (components removed, steps removed), not A/Bs.

## Overall (camera, build-sub11)

| group | n | success | mean pts | weight | contest pts |
|---|---|---|---|---|---|
| standin | 2488 | 91.2% | 86.0 | 0.75 | 64.53 |
| bn | 320 | 100.0% | 84.0 | 0.125 | 10.50 |
| tray | 160 | 100.0% | 107.5 | 0.125 | 13.44 |

contest total (stand-in proxy) = **88.47**; 0 episodes lost to errors/disconnects

| group (truth) | n | mean pts |
|---|---|---|
| standin | 458 | 94.0 |
| bn | 80 | 84.0 |
| tray | 62 | 107.5 |

### Paired camera vs truth (same task, seed, profile)

| group | pairs | truth - camera pts | cam ok % | truth ok % | cam Q (ok) | truth Q (ok) | cam steps (both ok) | truth steps (both ok) |
|---|---|---|---|---|---|---|---|---|
| bn | 80 | -0.24 | 100.0 | 100.0 | 0.979 | 0.977 | 626 | 638 |
| standin | 458 | 7.35 | 91.9 | 98.9 | 0.850 | 0.889 | 313 | 295 |
| tray | 62 | 0.10 | 100.0 | 100.0 | 1.000 | 1.000 | 129 | 128 |

## Precision: final placement error vs tolerance (camera)

Per goal part, final engine measure (the success-hold Q is the minimum over the hold; this is the end of the episode).

| part | seat kind | n(ok reps) | mean Q | Q<0.95 | med pos err mm | tol mm | med err/tol | limiting measure (Q<1) |
|---|---|---|---|---|---|---|---|---|
| bolt_m30x100 | hole_vertical | 255 | 0.575 | 85% | 1.78 | 3.00 | 0.59 | position:223 |
| washer_m33 | hole_vertical | 269 | 0.809 | 62% | 1.68 | 5.00 | 0.34 | position:183 |
| bolt_m24x70 | hole_vertical | 251 | 0.826 | 47% | 0.76 | 3.00 | 0.25 | position:132 |
| bolt_m16x50 | hole_vertical | 513 | 0.923 | 27% | 0.51 | 3.00 | 0.17 | position:164, tilt:3 |
| washer_m20 | hole_vertical | 76 | 0.622 | 78% | 2.48 | 5.00 | 0.50 | position:60, tilt:6 |
| washer_m20 | on_bolt on-bolt | 26 | 0.352 | 96% | 1.52 | 3.00 | 0.51 | tilt:10, height:9 |
| washer_m16 | on_bolt on-bolt | 21 | 0.460 | 95% | 0.22 | 1.00 | 0.22 | height:11, tilt:6 |
| nut_m36 | hex_pocket | 174 | 0.937 | 19% | 0.52 | 3.50 | 0.15 | position:43 |
| washer_m33 | on_bolt on-bolt | 48 | 0.780 | 69% | 0.93 | 2.50 | 0.37 | position:36 |
| nut_m24 | hex_pocket | 181 | 0.976 | 9% | 0.40 | 3.50 | 0.11 | position:28 |
| nut_m30 | hex_pocket | 613 | 0.995 | 1% | 0.30 | 3.50 | 0.08 | position:12 |
| bolt_m16x50 | tray | 56 | 1.000 | 0% | - | - | - | - |
| bolt_m30x100 | tray | 56 | 1.000 | 0% | - | - | - | - |
| bolt_m24x70 | tray | 16 | 1.000 | 0% | - | - | - | - |

### Q loss by the engine's limiting measure (contest pts = group weight x mean pts lost per rep)

steady = loss if Q were the value at the end of the episode (the part's final pose); transient = extra loss because an earlier sample of the 6-step success hold was worse (the part still settling, a pad dragging it...).

| group | limiting measure | seat kind | n reps | steady | transient | contest pts |
|---|---|---|---|---|---|---|
| standin | position | hole_vertical | 525 | 1.334 | 0.155 | 1.489 |
| standin | height | on_bolt | 53 | 0.162 | 0.110 | 0.272 |
| standin | height | hole_vertical | 45 | 0.065 | 0.125 | 0.190 |
| standin | position | on_bolt | 29 | 0.087 | 0.007 | 0.094 |
| standin | position | hex_pocket | 75 | 0.088 | 0.002 | 0.090 |
| bn | position | hole_vertical | 81 | 0.079 | 0.000 | 0.079 |
| standin | tilt | on_bolt | 9 | 0.055 | 0.007 | 0.062 |
| standin | tilt | hole_vertical | 12 | 0.024 | 0.009 | 0.033 |
| bn | position | hex_pocket | 3 | 0.004 | 0.000 | 0.004 |
| standin | tilt | tray | 9 | 0.000 | 0.002 | 0.002 |
| standin | tilt | ? | 1 | 0.001 | 0.000 | 0.001 |

Total Q loss = **2.32 contest pts** (steady 1.90, transient within the hold 0.42).

Transient cases: 223; worst sample is a median -2 steps after the pads opened (5 steps before the episode end); phase at that sample: release:198, centre:11, approach:7, close:3; mean Q gap end-vs-hold 0.23.

## Error components at the release (position-limited placements, xy)

total = true part xy at the end - true seat xy = seat aim (seat estimate error + touch/probe corrections) + in-hand + tracking + release; 'proj' = signed projection of each component on the total error direction (mm); 'dQ' = Q gained if that component were zero (mean over reps with Q<0.999).

886 low-Q position cases of 2261 position-limited placements. Reconstruction vs engine position error (median |diff|): 0.01 mm.

| component | mean |v| mm | mean proj mm | dQ if zero | dominant in n | share |
|---|---|---|---|---|---|
| seat_aim | 3.07 | -0.20 | -0.082 | 283 | 32% |
| in_hand | 1.74 | 0.48 | -0.123 | 120 | 14% |
| tracking | 1.34 | 0.42 | -0.049 | 113 | 13% |
| release | 2.32 | 1.01 | 0.054 | 370 | 42% |

### by part x seat kind (mean projection per component, mm)

| part | seat kind | n low-Q | mean Q | err/tol | err before release mm (med) | final err mm (med) | seat_aim | in_hand | tracking | release | dominant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bolt_m30x100 | hole_vertical | 223 | 0.51 | 0.61 | 1.30 | 1.85 | -1.93 | 1.85 | 0.02 | 1.84 | release:161, seat_aim:32 |
| washer_m33 | hole_vertical | 183 | 0.72 | 0.46 | 1.52 | 2.10 | 0.84 | 0.18 | 0.04 | 1.25 | release:88, seat_aim:74 |
| bolt_m16x50 | hole_vertical | 163 | 0.78 | 0.41 | 0.93 | 0.62 | 0.85 | 0.11 | 0.21 | -0.40 | release:43, seat_aim:42 |
| bolt_m24x70 | hole_vertical | 132 | 0.67 | 0.48 | 1.19 | 0.98 | 1.51 | 0.13 | -0.12 | -0.54 | seat_aim:66, in_hand:26 |
| washer_m20 | hole_vertical | 60 | 0.59 | 0.56 | 2.59 | 2.61 | -3.38 | -1.35 | 4.86 | 2.66 | tracking:45, release:10 |
| nut_m36 | hex_pocket | 41 | 0.76 | 0.43 | 1.31 | 1.27 | 1.44 | 0.12 | -0.00 | -0.05 | seat_aim:30, in_hand:6 |
| washer_m33 | on_bolt | 36 | 0.71 | 0.47 | 2.32 | 2.24 | -3.60 | 0.49 | 1.42 | 5.51 | release:35, seat_aim:1 |
| nut_m24 | hex_pocket | 28 | 0.84 | 0.37 | 1.16 | 1.06 | 1.25 | 0.06 | 0.05 | -0.08 | seat_aim:24, in_hand:3 |
| nut_m30 | hex_pocket | 11 | 0.76 | 0.43 | 1.38 | 1.17 | 1.16 | -0.02 | -0.06 | 0.44 | seat_aim:9, release:1 |
| washer_m20 | on_bolt | 6 | 0.61 | 0.54 | 3.45 | 2.03 | -2.46 | 0.16 | 0.27 | 4.05 | release:5, seat_aim:1 |
| washer_m16 | on_bolt | 3 | 0.80 | 0.40 | 2.41 | 4.93 | 1.92 | 0.17 | -1.26 | 3.92 | release:3 |

### (a) perception before the grasp and (b) in-hand offset (all placements with a release)

| kit | n | perception xy med mm (at close) | p90 | in-hand xy med at lift | in-hand xy med at release | p90 |
|---|---|---|---|---|---|---|
| bolt_m16x50 | 568 | 1.39 | 4.31 | 1.85 | 0.82 | 2.24 |
| bolt_m24x70 | 267 | 1.57 | 4.94 | 1.72 | 1.50 | 2.43 |
| bolt_m30x100 | 311 | 1.68 | 6.55 | 1.62 | 1.35 | 2.93 |
| nut_m24 | 181 | 2.04 | 2.87 | 0.25 | 0.30 | 0.65 |
| nut_m30 | 612 | 2.10 | 2.76 | 0.26 | 0.33 | 0.71 |
| nut_m36 | 172 | 1.81 | 3.13 | 0.28 | 0.45 | 0.89 |
| washer_m16 | 21 | 4.97 | 7.69 | 0.52 | 1.30 | 5.85 |
| washer_m20 | 102 | 4.79 | 5.73 | 0.46 | 3.06 | 3.58 |
| washer_m33 | 317 | 5.28 | 5.87 | 0.34 | 0.68 | 1.15 |

### (c)/(d) release disturbance and flange tracking at the release

| part | seat kind | n | release move xy med mm | p90 | flange cmd-live med mm | p90 |
|---|---|---|---|---|---|---|
| bolt_m16x50 | hole_vertical | 512 | 0.71 | 1.63 | 0.76 | 1.11 |
| bolt_m16x50 | tray | 56 | 1.79 | 4.85 | 33.84 | 43.29 |
| bolt_m24x70 | hole_vertical | 251 | 0.58 | 1.36 | 0.62 | 1.92 |
| bolt_m24x70 | tray | 16 | 2.45 | 4.43 | 36.61 | 40.05 |
| bolt_m30x100 | hole_vertical | 255 | 2.13 | 3.72 | 0.87 | 2.58 |
| bolt_m30x100 | tray | 56 | 1.56 | 3.40 | 5.84 | 41.10 |
| nut_m24 | hex_pocket | 181 | 0.15 | 0.28 | 0.30 | 0.76 |
| nut_m30 | hex_pocket | 612 | 0.12 | 0.27 | 0.51 | 0.86 |
| nut_m36 | hex_pocket | 172 | 0.17 | 0.35 | 0.74 | 1.10 |
| washer_m16 | on_bolt | 21 | 3.85 | 7.61 | 2.19 | 2.92 |
| washer_m20 | hole_vertical | 76 | 3.35 | 5.84 | 31.37 | 31.95 |
| washer_m20 | on_bolt | 26 | 5.93 | 16.40 | 2.20 | 2.88 |
| washer_m33 | hole_vertical | 269 | 0.99 | 2.87 | 0.46 | 0.66 |
| washer_m33 | on_bolt | 48 | 4.30 | 9.31 | 3.14 | 4.77 |

## Speed: steps per completed rep by phase class

| group | arm | n ok | steps | approach | descend | close/grasp | lift | carry | place(lower/insert) | centre/probe/push | release | look | laydown | home/park |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| standin | cam | 2270 | 316 | 54.9 | 23.1 | 11.8 | 5.9 | 69.5 | 26.2 | 79.3 | 18.2 | 23.9 | 2.8 | 0.1 |
| standin | truth | 453 | 300 | 51.3 | 18.1 | 8.9 | 5.8 | 69.6 | 24.3 | 78.1 | 17.8 | 23.1 | 3.1 | 0.0 |
| bn | cam | 320 | 619 | 86.6 | 30.6 | 16.4 | 9.4 | 113.9 | 41.8 | 209.4 | 35.8 | 59.4 | 15.8 | 0.0 |
| bn | truth | 80 | 638 | 88.1 | 31.6 | 16.1 | 9.5 | 118.7 | 42.2 | 214.7 | 37.1 | 61.1 | 18.6 | 0.0 |
| tray | cam | 160 | 128 | 41.1 | 12.4 | 6.0 | 4.0 | 47.6 | 9.8 | 0.0 | 7.5 | 0.0 | 0.0 | 0.0 |
| tray | truth | 62 | 128 | 41.5 | 12.2 | 6.0 | 4.0 | 47.0 | 9.8 | 0.0 | 7.4 | 0.0 | 0.0 | 0.0 |

### How the steps are spent (per completed rep)

| group | arm | steps | move:limit | move:near | move:slow | still:look | still:gripper | still:servo-wait | still:other | still lag>1mm | still lag>3mm | ramp waste (step-eq, free space) | retry-attempt steps | looks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| standin | cam | 316 | 26.2 | 65.9 | 124.4 | 25.8 | 31.0 | 37.2 | 5.2 | 60.5 | 43.8 | 31.3 | 28.6 | 2.8 |
| standin | truth | 300 | 26.1 | 61.1 | 118.4 | 28.1 | 28.5 | 33.1 | 4.9 | 57.4 | 40.4 | 29.2 | 12.8 | 2.6 |
| bn | cam | 619 | 29.2 | 186.3 | 230.5 | 37.6 | 56.0 | 68.5 | 11.1 | 89.2 | 59.6 | 47.4 | 70.7 | 4.4 |
| bn | truth | 638 | 29.8 | 193.5 | 231.8 | 44.2 | 56.6 | 69.7 | 12.2 | 96.5 | 65.2 | 45.3 | 76.6 | 4.5 |
| tray | cam | 128 | 21.1 | 28.4 | 41.4 | 9.8 | 13.5 | 14.1 | 0.0 | 28.6 | 21.3 | 17.2 | 0.0 | 1.0 |
| tray | truth | 128 | 20.8 | 28.4 | 39.7 | 11.3 | 13.4 | 14.2 | 0.0 | 29.9 | 22.0 | 15.8 | 0.0 | 1.0 |

Definitions: move:limit = 0.05 rad clamp or 0.48+ m/s flange; still = joint delta <= 0.0003 rad; still:look = within 12 steps of a hover/verify/place_pre look; still:gripper = pads moving after a gripper command; still:servo-wait = lag > 1 mm behind the command (arm catching up); ramp waste = sum over free-space motion steps (approach/carry/lift/look moves) of (1 - utilisation of the binding limit).

### Waiting and slow steps by phase (camera, per completed rep)

| group | phase | servo-wait | gripper-wait | look | other still | slow move |
|---|---|---|---|---|---|---|
| standin | approach | 0.1 | 0.0 | 14.1 | 0.6 | 7.4 |
| standin | descend | 15.3 | 0.0 | 0.0 | 0.0 | 7.3 |
| standin | close/grasp | 0.0 | 10.9 | 0.0 | 0.0 | 0.9 |
| standin | lift | 0.1 | 0.0 | 0.0 | 0.0 | 5.8 |
| standin | carry | 3.0 | 0.0 | 0.6 | 0.3 | 42.3 |
| standin | place(lower/insert) | 5.1 | 0.0 | 0.2 | 0.0 | 20.9 |
| standin | centre/probe/push | 11.1 | 8.6 | 0.3 | 4.1 | 31.3 |
| standin | release | 2.1 | 11.4 | 0.0 | 0.0 | 4.5 |
| standin | look | 0.0 | 0.0 | 10.6 | 0.2 | 2.8 |
| standin | laydown | 0.3 | 0.0 | 0.0 | 0.0 | 1.3 |
| bn | approach | 0.0 | 0.0 | 21.4 | 0.0 | 12.3 |
| bn | descend | 19.4 | 0.0 | 0.0 | 0.0 | 9.9 |
| bn | close/grasp | 0.0 | 16.0 | 0.0 | 0.0 | 0.4 |
| bn | lift | 0.1 | 0.0 | 0.0 | 0.0 | 9.3 |
| bn | carry | 6.2 | 0.0 | 0.1 | 0.0 | 43.5 |
| bn | place(lower/insert) | 3.1 | 0.0 | 0.0 | 0.0 | 38.7 |
| bn | centre/probe/push | 32.1 | 22.2 | 0.3 | 10.8 | 93.4 |
| bn | release | 6.1 | 17.8 | 0.0 | 0.0 | 11.9 |
| bn | look | 0.0 | 0.0 | 15.8 | 0.3 | 4.0 |
| bn | laydown | 1.5 | 0.0 | 0.0 | 0.0 | 7.2 |
| tray | approach | 0.0 | 0.0 | 9.8 | 0.0 | 4.7 |
| tray | descend | 8.0 | 0.0 | 0.0 | 0.0 | 4.0 |
| tray | close/grasp | 0.0 | 6.0 | 0.0 | 0.0 | 0.0 |
| tray | lift | 0.0 | 0.0 | 0.0 | 0.0 | 4.0 |
| tray | carry | 0.5 | 0.0 | 0.0 | 0.0 | 24.4 |
| tray | place(lower/insert) | 5.6 | 0.0 | 0.0 | 0.0 | 4.2 |
| tray | release | 0.0 | 7.4 | 0.0 | 0.0 | 0.1 |

### Slow reps (steps bins) and loops

| group | steps bin | n | mean steps | mean pts | retry steps | retries/ep | re-open/ep | grasp missed/ep | dropped/ep | looks |
|---|---|---|---|---|---|---|---|---|---|---|
| standin | 0-200 | 877 | 139 | 104.1 | 0 | 0.06 | 0.00 | 0.00 | 0.00 | 1.1 |
| standin | 200-350 | 611 | 258 | 93.3 | 6 | 0.37 | 0.01 | 0.03 | 0.00 | 2.1 |
| standin | 350-600 | 518 | 425 | 86.0 | 35 | 0.85 | 0.01 | 0.10 | 0.02 | 3.9 |
| standin | 600-900 | 177 | 724 | 79.2 | 151 | 1.64 | 0.04 | 0.62 | 0.07 | 6.5 |
| standin | 900-1300 | 87 | 1021 | 75.5 | 192 | 2.62 | 0.05 | 1.13 | 0.14 | 9.8 |
| bn | 350-600 | 148 | 537 | 85.8 | 10 | 0.09 | 0.00 | 0.06 | 0.02 | 3.1 |
| bn | 600-900 | 168 | 683 | 82.7 | 116 | 1.20 | 0.00 | 0.02 | 0.01 | 5.4 |
| bn | 900-1300 | 4 | 980 | 76.2 | 415 | 2.50 | 0.00 | 0.75 | 1.00 | 8.0 |
| tray | 0-200 | 158 | 127 | 107.6 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 1.0 |
| tray | 200-350 | 2 | 220 | 99.5 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 1.0 |

## Same components on TRUTH state (controller floor; perception terms are 0)

122 low-Q position cases of 490

| component | mean |v| mm | mean proj mm | dominant in n |
|---|---|---|---|
| seat_aim | 1.37 | 0.09 | 31 |
| in_hand | 1.18 | -0.08 | 14 |
| tracking | 1.32 | 0.30 | 26 |
| release | 1.55 | 1.04 | 51 |

## Ranked counterfactual fixes (expected contest points on successful camera reps; upper bounds, not A/Bs)

Precision rows recompute the engine Q (1 inside 25% of the tolerance, 0 at it) with one error component of the final position removed; speed rows remove steps and rescore 10 Q log2(steps/new steps). Contest pts = sum over groups of weight x mean gain per rep (stand-ins 0.75, b&n 0.125, tray 0.125). Failure rows are not included (see the family table).

| fix (counterfactual) | reps affected | contest pts |
|---|---|---|
| speed: servo-wait steps -100% (ceiling) | 2750 | 1.453 |
| precision: zero release | 548 | 0.946 |
| precision: zero seat aim | 441 | 0.777 |
| speed: servo-wait steps -50% | 2750 | 0.703 |
| speed: free-space ramp waste -50% | 2750 | 0.694 |
| speed: retry-attempt steps removed (loops) | 422 | 0.639 |
| precision: height/tilt/alignment measures perfect | 675 | 0.632 |
| precision: zero tracking | 451 | 0.575 |
| precision: zero in hand | 357 | 0.483 |
| speed: slow precision moves (centre/probe/insert/descend) -25% | 2750 | 0.483 |
| speed: look steps -50% | 2744 | 0.459 |
| speed: gripper waits -30% | 2750 | 0.373 |

## Loss vs a perfect rep at the truth teacher's median steps (per rep; contest pts below)

| group | n | fail | Q | speed (vs truth steps) | total |
|---|---|---|---|---|---|
| standin | 2488 | 8.01 | 2.98 | 0.53 | 11.52 |
| bn | 320 | 0.00 | 0.66 | -0.20 | 0.47 |
| tray | 160 | 0.00 | 0.00 | 1.37 | 1.37 |

contest pts lost: fail **6.01**, Q **2.32**, speed vs truth **0.54** (speed can be negative: faster than the truth median). The truth teacher itself is the floor for speed here; all speed counterfactuals below are changes to the controller, not to perception.

### Commanded speed of moving steps (util = max(|dq|/0.05 rad, flange speed/0.5 m/s)), per completed camera rep

| phase | 0.0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 | >=1.0 | moving steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| approach | 1.1 | 0.8 | 0.8 | 0.8 | 0.6 | 0.8 | 0.9 | 0.9 | 1.2 | 32.4 | 2.3 | 42.5 |
| descend | 0.0 | 0.1 | 1.6 | 0.7 | 0.0 | 0.0 | 4.4 | 0.4 | 0.1 | 0.6 | 0.0 | 8.0 |
| lift | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 5.5 | 0.4 | 0.1 | 0.0 | 0.0 | 6.1 |
| carry | 4.8 | 1.2 | 2.1 | 3.3 | 3.9 | 5.0 | 14.5 | 3.8 | 2.6 | 25.0 | 3.0 | 69.4 |
| place | 3.4 | 14.1 | 1.6 | 0.6 | 0.3 | 0.1 | 1.3 | 0.8 | 0.0 | 0.0 | 0.0 | 22.0 |
| centre/probe/push | 22.0 | 5.6 | 5.4 | 0.3 | 0.1 | 0.1 | 2.3 | 0.9 | 0.1 | 25.6 | 0.0 | 62.3 |
| release | 0.0 | 0.0 | 0.5 | 0.3 | 0.1 | 0.2 | 3.0 | 0.7 | 0.2 | 0.1 | 0.0 | 5.2 |
| close | 0.0 | 0.0 | 0.1 | 0.1 | 0.0 | 0.0 | 0.4 | 0.1 | 0.0 | 0.0 | 0.0 | 0.8 |

### Seat estimate error at the release (the target the teacher aims at vs the true seat, xy mm)

| profile | seat kind | n | median | p90 |
|---|---|---|---|---|
| public | hex_pocket | 727 | 1.16 | 2.30 |
| public | hole_vertical | 1004 | 1.12 | 2.28 |
| public | on_bolt | 92 | 4.55 | 9.54 |
| wide | hex_pocket | 258 | 1.28 | 2.66 |
| wide | hole_vertical | 443 | 1.34 | 2.66 |
| wide | on_bolt | 58 | 5.54 | 13.44 |

### Tracking at the release: 68 of 886 low-Q position cases have the flange > 8 mm behind its command (a stall against contact or a still-moving arm), the rest 818 have median lag 0.76 mm.

stalled by part/seat: washer_m20/hole_vertical:60, bolt_m30x100/hole_vertical:7, bolt_m24x70/hole_vertical:1

### Precision counterfactual per family (contest pts if that component were zero)

| group | family | seat aim | in hand | tracking | release |
|---|---|---|---|---|---|
| standin | over_washer | 0.252 | 0.154 | 0.150 | 0.294 |
| standin | bore_bolt | 0.082 | 0.028 | 0.067 | 0.108 |
| standin | through_bolt | 0.069 | 0.057 | 0.039 | 0.096 |
| standin | onbolt_washer | 0.042 | 0.057 | 0.052 | 0.055 |
| standin | multi2 | 0.041 | 0.032 | 0.028 | 0.101 |
| bn | b&n | 0.039 | 0.035 | 0.051 | 0.058 |
| standin | size | 0.030 | 0.014 | 0.052 | 0.035 |
| standin | cov:cov_washer_over_bore | 0.044 | 0.023 | 0.017 | 0.033 |
| standin | cov:cov_bolt_m30_hole | 0.030 | 0.007 | 0.016 | 0.040 |
| standin | multi2o | 0.025 | 0.012 | 0.014 | 0.011 |
| standin | cov:cov_bolt_through_washer | 0.014 | 0.008 | 0.011 | 0.026 |
| standin | cov:cov2_through_washer | 0.021 | 0.014 | 0.004 | 0.009 |
| standin | sort | 0.011 | 0.002 | 0.013 | 0.018 |
| standin | cov:cov2_decoy_bolt | 0.007 | 0.003 | 0.015 | 0.014 |
| standin | hex_nut | 0.025 | 0.005 | 0.007 | 0.001 |
| standin | cov:cov_washer_on_bolt | 0.000 | 0.015 | 0.002 | 0.011 |
| standin | cov:cov_two_bolts_ordered | 0.008 | 0.001 | 0.011 | 0.004 |
| standin | cov:cov2_nut_then_bolt_ordered | 0.008 | 0.001 | 0.006 | 0.004 |

## Score decomposition by family (camera)

fail = pts lost on failed reps vs an 85-pt rep; Q = (1-Q)(5+B); speed = 10 Q log2(steps / truth-median steps of the same form), positive = slower than truth. All per rep.

| group | family | n | ok | mean pts | fail loss | Q loss | speed loss vs truth | mean steps (ok) |
|---|---|---|---|---|---|---|---|---|
| standin | onbolt_washer | 120 | 63% | 51.7 | 30.70 | 9.62 | 0.98 | 319 |
| standin | multi2 | 280 | 87% | 75.6 | 10.36 | 2.11 | 0.39 | 501 |
| standin | multi2o | 200 | 81% | 72.1 | 15.66 | 1.00 | 0.21 | 454 |
| standin | tray_nut | 240 | 90% | 94.4 | 8.14 | 0.00 | 1.12 | 170 |
| standin | through_bolt | 120 | 90% | 72.5 | 8.01 | 9.84 | 0.36 | 402 |
| standin | over_washer | 160 | 98% | 90.1 | 1.59 | 10.88 | 0.36 | 177 |
| standin | bore_bolt | 120 | 88% | 79.7 | 10.57 | 5.24 | 0.38 | 273 |
| standin | sort | 80 | 84% | 64.7 | 12.62 | 2.27 | 0.03 | 945 |
| standin | cov:cov3_washer_m16_on_bolt | 16 | 25% | 22.8 | 61.64 | 2.76 | 0.37 | 415 |
| standin | size | 160 | 97% | 95.3 | 2.65 | 1.53 | -1.87 | 242 |
| standin | stand_bolt | 80 | 100% | 98.0 | 0.00 | 0.08 | 4.42 | 287 |
| standin | cov:cov_bolt_m30_hole | 16 | 88% | 71.6 | 10.46 | 11.59 | -1.26 | 310 |
| standin | cov:cov_washer_on_bolt | 16 | 94% | 79.4 | 5.31 | 14.18 | 0.77 | 222 |
| standin | tray_washer | 160 | 98% | 105.2 | 1.59 | 0.00 | 0.43 | 131 |
| standin | cov:cov_bolt_through_washer | 16 | 94% | 74.2 | 5.05 | 12.55 | 0.20 | 362 |
| standin | cov:cov2_sort_three_bolts | 16 | 81% | 62.7 | 14.09 | 2.56 | 0.52 | 986 |
| standin | hex_nut | 120 | 99% | 93.7 | 0.68 | 0.87 | 0.70 | 299 |
| standin | cov:cov_washer_over_bore | 32 | 100% | 97.2 | 0.00 | 7.17 | 0.07 | 157 |
| standin | cov:cov2_nut_then_bolt_ordered | 16 | 88% | 73.2 | 9.60 | 3.23 | -0.96 | 559 |
| standin | tray_bolt | 120 | 99% | 106.3 | 0.71 | 0.00 | 0.76 | 133 |
| standin | cov:cov2_through_washer | 16 | 100% | 84.6 | 0.00 | 7.92 | 0.07 | 357 |
| standin | cov:cov_two_bolts_ordered | 16 | 100% | 80.6 | 0.00 | 4.27 | 0.81 | 615 |
| standin | cov:cov_bolt_m16_hole | 16 | 94% | 89.5 | 5.31 | 1.15 | -1.95 | 273 |
| standin | cov:cov_bolt_nut_washer | 16 | 100% | 78.9 | 0.00 | 3.34 | 0.99 | 730 |
| standin | cov:cov_bolt_m24_hole | 16 | 94% | 89.6 | 5.09 | 1.31 | -2.19 | 273 |
| standin | cov:cov3_nut_m12_tray | 16 | 100% | 104.8 | 0.00 | 0.00 | 3.96 | 168 |
| standin | cov:cov_nut_m24_pocket | 16 | 100% | 96.1 | 0.00 | 0.37 | 2.00 | 273 |
| tray | tray(public) | 160 | 100% | 107.5 | 0.00 | 0.00 | 1.37 | 128 |
| bn | b&n | 320 | 100% | 84.0 | 0.00 | 0.66 | -0.19 | 619 |
| standin | cov:cov2_clutter_to_tray | 16 | 100% | 89.2 | 0.00 | 0.33 | 0.72 | 454 |
| standin | cov:cov2_stand_m30_tray | 16 | 100% | 99.8 | 0.00 | 0.00 | 0.77 | 219 |
| standin | cov:cov_three_nuts | 16 | 100% | 80.1 | 0.00 | 0.56 | 0.10 | 813 |
| standin | cov:cov3_washer_m16_tray | 16 | 100% | 108.3 | 0.00 | 0.00 | 0.24 | 119 |
| standin | cov:cov_washer_tray | 16 | 100% | 110.4 | 0.00 | 0.00 | 0.21 | 104 |
| standin | cov:cov3_washer_m20_tray | 16 | 100% | 108.0 | 0.00 | 0.00 | 0.18 | 122 |
| standin | cov:cov3_washer_m12_tray | 16 | 100% | 108.5 | 0.00 | 0.00 | 0.06 | 118 |
| standin | cov:cov_nut_m30_pocket | 16 | 100% | 95.8 | 0.00 | 0.66 | -0.93 | 275 |
| standin | cov:cov2_sort_bolt_two_nuts | 16 | 100% | 77.9 | 0.00 | 0.41 | -0.72 | 956 |
| standin | cov:cov2_decoy_bolt | 16 | 100% | 92.9 | 0.00 | 3.57 | -3.89 | 277 |
| standin | cov:cov_nut_tray | 16 | 100% | 105.2 | 0.00 | 0.00 | -0.51 | 155 |
| standin | cov:cov3_nut_m20_tray | 16 | 100% | 106.0 | 0.00 | 0.00 | -0.60 | 147 |
| standin | cov:cov2_decoy_nut | 16 | 100% | 96.1 | 0.00 | 0.56 | -1.41 | 271 |
| standin | cov:cov_bolt_standing_tray | 16 | 100% | 101.3 | 0.00 | 0.00 | -1.39 | 197 |
| standin | cov:cov_nut_m36_pocket | 16 | 100% | 97.4 | 0.00 | 0.24 | -1.65 | 252 |
| standin | cov:cov2_stand_m16_tray | 16 | 100% | 98.1 | 0.00 | 0.12 | -3.19 | 276 |
| standin | cov:cov_bolt_m16_tray | 16 | 100% | 103.6 | 0.00 | 0.00 | -5.11 | 204 |
| standin | cov:cov3_nut_m16_tray | 16 | 100% | 108.8 | 0.00 | 0.00 | -6.54 | 120 |
