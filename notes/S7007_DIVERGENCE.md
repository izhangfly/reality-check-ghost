# Seed 7007 (`bolt_and_nut_to_fixture`, `eval`) Divergence Forensics

## Verdict: Harness vs GPU Knife-Edge

**Not a harness/runner bug — x5 in-process matrices are valid.**

1. **`RC_TIME_SCALE=5` vs `1` is bit-identical**: `s7007.json` (`ts=5.0`) and `s7007t1.json` (`ts=1.0`) have zero diff across `points`, `steps`, `success`, `events`, `blog`, and `plog` (`76.225`, `757 steps`, `guard_fires.any == 0`, `ep_compute_s = 7.05..7.10 s` vs `EP_LEAN_S = 35 s`).
2. **Envelope / JPEG / proprio / action boundary / chunking match the judged runner**: both `rc_engine/schema.py` and `rc/common/types.py::obs_to_envelope` send native `640x360` schema-v3 JPEG (`quality=90`, `subsampling=0`), `TeacherPolicy._wire` emits single `joint_delta` (no chunking), and `eval_teacher_submission.py::_official_step` applies official engine limits.
3. **Root cause is a step-28 GPU/driver render + YOLO knife-edge amplified by two unguarded matcher/grasp holes**:
   - At step 28 (first hover over leaning `p3 = bolt_m16x50` at `[0.413, -0.043, 0.032]`), the hovering arm partially occludes `small_bolt` in both tripods while the wrist camera emits a single-view false-positive `bolt_m16x50` (`conf=0.758`, `xyxy=[139.6, 133.5, 198.3, 170.1]`) projected to `[0.265, +0.047, 0.012]` (166–175 mm away).
   - That exact phantom appears on **L40S too** (`s7007t1.json` `plog[8]`), but on H200/L40S the true leaning M16 stays barely above YOLO's threshold (`plog[7]`, `xy_mm=9.2`), so Pass 1 keeps `p3` and relegates the phantom to harmless `p4`.
   - On **A10** (and locally on **Mac CGL**), the occluded leaning M16 drops below threshold in `left` and `right`. Without `RC_MATCH_GUARD`, `Estimator._match` Pass 2 (`rematched_moved`) hands `p3` to the 175 mm phantom.
   - During `descend:p3` (steps 39–159, `max_steps=120`), the open gripper drives straight into the fixture block (`fixture_box_33/54/113/8`), scraping down the wall and closing onto the **fixture corner** at `r=0.323` (`30.9 mm`) — **not** the M24 shank (which sits 361.7 mm away at `[0.665, -0.303]`). `grasped()` rejects `r=0.323 >= upper`, so `touch_mismatch()` never runs and `do_goal` treats it as an empty-air miss.
   - **A10 official (`0` pts) vs A10 in-process (`7.5` pts)**: both match **tick-for-tick through step 180** (`0` from above, `21` selftest `0.073`, `39` descend, `159` close, `165` grasp missed, `180` attempt 2 lying). They diverge by 1 step during attempt 2 (`descend:p3` at `420` vs `421`, `approach:p0` at `571` vs `568`) due to container library version drift (`ghcr.io/lucasucal/rc-policy:v13` uses `torch 2.14.1` / `numpy 2.2.6` / `opencv 4.13.0.92` vs `tools/evbolt_ab.py` `torch 2.15.0` / `numpy 2.5.5` / `opencv 5.1.0.95` — already visible as a 1-step diff on clean public seed `7006`: `532` vs `533`). After step 571, `gate7007_a10_replica.json` hits a blocked descent on `p0` (`602->722`, `814.2 N`), misses at `728`, and stalls in `push:p0` (`756->1200`), scoring `0` vs `7.5` (`p0` seated at `831` in `s7007a10.json`).
   - **`#205` (`s7007a10_205.json`)**: bit-identical to `s7007a10.json` (`diff_keys=[]`), because the jump occurs in `Estimator._match` Pass 2 before `_wrist_relook`.

## Unhandled Hole Found in `build-sub15L` (`5f29189`)

`build-sub15L` enables `RC_MATCH_GUARD=1` by default, which eliminates the step-28 phantom jump. However, `RC_MATCH_GUARD` only counts `hover` hints in `_approached` (`_approached['p3'] == 1 < 2`) and ignores `released` hints:

- After `p3` is grasped on attempt 1 and laid down (`Hint.RELEASED` at step 148), the laid-down bolt rests `100.5 mm` (`> match_radius = 80 mm`) away.
- `RC_MATCH_GUARD` blocks Pass 2 from following `p3` to the laid-down bolt, spawning a permanent orphan track (`p6`) that steals every subsequent Pass-1 match.
- On A10 (`s7007a10c.json`), this wasted **271 steps** (steps 196–467) and barely finished at step **1126** (`73.8` pts).
- On Mac CGL (`build-sub15L` @ `5f29189`), `p3` never recovered, hit a **1255.4 N** blocked descent, and **failed at step 1200 (`7.5` pts)**.

## First-Divergent-Tick Table (`bolt_and_nut_to_fixture` seed `7007`, `eval`)

| Pair | First Divergent Tick | Mechanism | Outcome |
|---|---|---|---|
| `s7007.json` (L40S `ts=5`) vs `s7007t1.json` (L40S `ts=1`) | **None** (`diff_keys=[]`) | `RC_TIME_SCALE` never fires (`ep_compute_s=7.1s << 35s`) | `76.225` (757 steps) == `76.225` (757 steps) |
| `s7007a10.json` (A10 base) vs `s7007a10_205.json` (`+#205`) | **None** (`diff_keys=[]`) | Jump happens in `_match` Pass 2, not `_wrist_relook` | `7.5` (1200) == `7.5` (1200); with guard `73.763` == `73.763` |
| H200 (`gate7007.json`) / L40S (`s7007t1.json`) vs A10 (`gate7007_a10_replica.json` / `s7007a10.json`) | **Step 28** (first hover refresh) | Occluded leaning M16 drops below YOLO threshold on A10 (kept on H200/L40S); `_match` Pass 2 hands `p3` to 175 mm wrist phantom | H200 `82.490` (714) / L40S `76.225` (757) vs A10 `0.0` / `7.5` (1200) |
| A10 official (`gate7007_a10_replica.json`) vs A10 in-process (`s7007a10.json`) | **Step 180->420** (`descend:p3` at `420` vs `421`; `0..180` tick-identical) | Container stack version drift (`torch 2.14.1 / opencv 4.13` vs `2.15.0 / 5.1.0`); `p0` then blocks at `602->722` (`814.2 N`) and stalls in `push:p0` | Official `0.0` (1200) vs In-process `7.5` (1200, `p0` seated) |
| `s7007a10.json` (base) vs `s7007a10c.json` (`+RC_MATCH_GUARD=1`) | **Step 28** (`p3` kept at leaning M16, phantom relegated to `p4`) | Pass 2 blocked on first hover (`_approached['p3']==1 < 2`); later wastes 271 steps after step-148 laydown due to missing `released` unlock | `7.5` (1200) -> `73.763` (1126 steps) |

## Surgical Default-Off Guards Added

All guards default **OFF** so existing `build-sub15L` behavior is unchanged unless opted in:

1. **`RC_MATCH_GUARD_RELEASED=1`** (`rc/perception/fastener_source.py` + vendored `submission/teacher/ghost/perception/__init__.py`): on `hint("released", part, step)`, sets `_approached[part] = max(_approached.get(part, 0), 2)` so `RC_MATCH_GUARD` follows parts the arm itself carried and laid down > 80 mm away, while still blocking step-28 first-hover phantom jumps.
2. **`TeacherConfig.blocked_descent_reacquire=True`** (`rc/oracle/fastener_teacher.py` + vendored `submission/teacher/ghost/fastener_teacher.py`): aborts a camera-source grasp descent that stalls (`< 2 mm` live travel over `12` steps after `18` grace steps) while `> 20 mm` short of target, skips `close`, and lifts + rescans.
3. **`TeacherConfig.overwidth_miss_relook=True`** (`rc/oracle/fastener_teacher.py` + vendored `submission/teacher/ghost/fastener_teacher.py`): records over-width rejects (`r > empty + 0.02` and `r >= max(upper, exp + 0.06)`, e.g. `0.323` / `30.9 mm` fixture clamp) in `grasped()` and forces an immediate relook (plus rescan if stale) on the first miss instead of retrying the same bad pose blindly.

### Local Mac CGL Verification (`bolt_and_nut_to_fixture` seed `7007`, `eval`)

| Arm | Success | Score | Quality | Steps | Peak TCP Force |
|---|---:|---:|---:|---:|---:|
| `build-sub15L` (`5f29189` baseline) | False | `7.500` | `0.000` | 1200 | `1255.4 N` |
| `build-sub15L` + `RC_MATCH_GUARD_RELEASED=1` | **True** | **`79.739`** | **`1.000`** | **864** | **`62.1 N`** |
| `RC_MATCH_GUARD=0` + `blocked_descent_reacquire=True, overwidth_miss_relook=True` | **True** | **`76.982`** | **`1.000`** | **1046** | **`102.4 N`** |
