# Washer onto a standing bolt: truth-state parameter sweep (28 Nov, Tejas's agent)

Branch `sweep-washer-onbolt` (from build-sub10 8b20cf5). Pack: `configs/sweep_washer_onbolt` (9 stand-in layouts of
sweep batches b1-b7c x 4 washer/bolt pairs the engine accepts: M16-M16, M20-M16, M33-M24, M33-M30; an M12 washer fits
no bolt). Truth state, no cameras, engine 60b22ac, Modal CPU packed (tools/modal_eval_packed.py --state truth --plan).
Plans and tables: `tools/sweep_washer_onbolt_plan.py`. Rows: `docs/sweep_runs/washer_onbolt_truth.json.gz`.

## Main finding
The truth failures of M16/M20 washers on the M16 bolt are the soft close, not the placement. sub10 has
soft_close_depth 0.008: M16-on-M16 20/54 success (Q 0.07, 614 steps), M20-on-M16 50/54. At 0.002: 52/54 and 54/54.
soft_close_depth has a cliff below ~0.0013 (0.0012: M16 33/54) and degrades above 0.002 (0.0025: M16 45/54, M20 Q 0.22).

## Knobs (TeacherConfig, defaults = the old hard-coded values)
onbolt_c_up 0.002, onbolt_pre_up 0.015, onbolt_release_margin -1 (= release_margin 0.012), onbolt_release_up 0.05,
onbolt_ring_r1 0.0015, onbolt_ring_r2 0.003, onbolt_ring_r3 0 (off), onbolt_ring_n 6, onbolt_desc_v -1 (= v_fine 0.06).
Harness: `--cfg truth_bolt_xy_mm=3` (and truth_bolt_z_mm) adds a fixed per-episode offset to every bolt's estimate in
the truth state, a stand-in for a camera error (0 / 1.5 / 3 mm sigma per axis).

## Result (fresh seeds 9810501-9810506, 216 eps per row)
    arm                 n   ok%     Q  Qall   pts  steps |       m16_m16       |       m20_m16       |       m33_m24       |       m33_m30      
                                                         |    ok  Q   steps    |    ok  Q   steps    |    ok  Q   steps    |    ok  Q   steps   
    f_n1.5_S3_sc15    216  98.1 0.623 0.611  88.2    192 |  52/54  0.66  197   |  54/54  0.64  181   |  53/54  0.58  193   |  53/54  0.61  198  
    f_n0_base(sc0.002)  216  98.1 0.561 0.550  86.0    196 |  52/54  0.46  185   |  54/54  0.68  186   |  53/54  0.53  201   |  53/54  0.57  210  
    f_n0_S1_sc20      216  99.5 0.624 0.621  89.5    191 |  54/54  0.49  181   |  54/54  0.68  180   |  54/54  0.64  207   |  53/54  0.69  197  
    f_n0_S2_sc18      216  99.5 0.658 0.655  90.6    191 |  54/54  0.50  179   |  54/54  0.80  180   |  54/54  0.64  207   |  53/54  0.70  197  
    f_n3_base(sc0.002)  216  95.8 0.404 0.387  79.2    212 |  49/54  0.37  243   |  53/54  0.37  195   |  53/54  0.37  202   |  52/54  0.50  209  
    f_n1.5_base(sc0.002)  216  98.6 0.489 0.482  84.1    199 |  53/54  0.48  201   |  54/54  0.51  186   |  53/54  0.46  201   |  53/54  0.49  210  
    f_n0_S3_sc15      216  99.5 0.711 0.708  92.3    191 |  54/54  0.72  179   |  54/54  0.78  180   |  54/54  0.64  207   |  53/54  0.70  197  
    f_n1.5_S1_sc20    216  99.1 0.549 0.544  86.7    193 |  54/54  0.45  200   |  54/54  0.56  180   |  53/54  0.59  193   |  53/54  0.61  198  
    f_n1.5_S2_sc18    216  99.1 0.572 0.566  87.4    190 |  54/54  0.46  191   |  54/54  0.63  180   |  53/54  0.59  193   |  53/54  0.61  198  
    f_n0_sub10(sc0.008)  216  81.5 0.352 0.287  65.9    291 |  20/54  0.07  614   |  50/54  0.05  344   |  53/54  0.53  201   |  53/54  0.57  210  
    f_n1.5_sub10(sc0.008)  216  78.7 0.332 0.261  62.9    281 |  19/54  0.15  602   |  45/54  0.06  322   |  53/54  0.46  201   |  53/54  0.50  210  
    f_n3_sub10(sc0.008)  216  77.3 0.296 0.229  61.2    278 |  16/54  0.07  588   |  46/54  0.06  335   |  53/54  0.37  202   |  52/54  0.50  209  
    f_n3_S2_sc18      216  96.8 0.482 0.466  82.6    207 |  52/54  0.33  249   |  52/54  0.51  186   |  53/54  0.43  195   |  52/54  0.66  196  
    f_n3_S3_sc15      216  94.0 0.483 0.454  80.2    208 |  47/54  0.35  263   |  51/54  0.48  185   |  53/54  0.43  195   |  52/54  0.66  196  
    f_n3_S1_sc20      216  96.8 0.465 0.450  82.0    202 |  51/54  0.36  230   |  53/54  0.41  186   |  53/54  0.43  195   |  52/54  0.66  196  
    quality limiter (successes, all arms): {'washer_m16 position': 134, 'washer_m16 height': 355, 'washer_m16 tilt': 135, None: 177, 'washer_m20 tilt': 232, 'washer_m20 position': 317, 'washer_m20 height': 192, 'washer_m33 position': 522, 'washer_m33 height': 824, 'washer_m33 tilt': 126, 'bolt_m16x50 tilt': 37}

Settings: S1 = soft_close_depth=0.002,onbolt_c_up=0.008,onbolt_desc_v=0.09; S2 = soft_close_depth=0.0018 + same;
S3 = soft_close_depth=0.0015 + same. The arm name carries the noise level (n0 / n1.5 / n3 = bolt xy sigma in mm).

## Knobs that did nothing measurable (truth, 0 and 3 mm)
onbolt_ring_* (rings never run: under a bolt xy error the washer rests on the shank tip, the pads slide over it, the
site keeps following the command, so descend_watch reports no stall; failing eps end with the washer ~45 mm up on
the tip, no "stalled on the shank" event), onbolt_release_margin 0.02, onbolt_release_up 0.02 / 0.08, release_wait 5.
onbolt_desc_v 0.03 is worse (Q -0.05, 97% ok); 0.09-0.12 is faster and +Q. staged_release: +Q at 0 mm, no gain with c_up 0.008.
