# TeacherConfig hill-climbing (tools/tune_teacher.py), Alex's lane

Written by Alex's Claude, 28 Nov. Issue #30, branch `30-tune-teacher`. Code: `tools/tune_teacher.py` (search, sets,
statistics, local backend), `tools/modal_tune.py` (Modal CPU fan-out), `tests/test_tune_teacher.py`.

## What it does

CMA-ES over a TeacherConfig subspace. The objective is the **official engine points** of the judge-time package
(`submission/teacher`, `policy.teacher:TeacherPolicy`), played like `tools/eval_teacher_submission.py`: the same
request envelope, official joint limits (no adapter clip), physics only. Points are weighted like the leaderboard
(public tasks together 0.25, stand-ins 0.75). Each (task, seed) runs under two state sources:

- `truth`: simulator truth (`_TruthPerception`).
- `noisyfx:1.0` (default) = `rc.oracle.fastener_noisy.NoisyTruthSource` plus the camera path's fixture x offset
  (Tejas's finding: ~5-7 mm, bimodal). With p = 0.75 the fixture and every seat move by +-U(5, 7) mm along base x.
  `noisy:1.0` is the plain NoisyTruthSource.

Protective stops (a4979fc safety box) are counted in every summary (`protective_stops`, `stop_limits`).

Three disjoint sets, none touching seeds 100-123 (team judging) or 500-511 (main-session v3 baseline):

| set | tasks | seeds | used for |
|---|---|---|---|
| tune | 2 public + 18 stand-ins (v3) | `--resample`: 4 fresh seeds per generation | CMA ranking; the default re-runs on the same seeds |
| select | same 20 tasks | 8 fresh seeds | pick one of the top-K (ranked by advantage over the default) + the CMA mean |
| confirm | 2 public + 8 **held-out** stand-ins (never tuned on) | 32 / 24 fresh seeds | one paired run, chosen vs default |

An override JSON (`configs/teacher_tuned/<engine>_<run>.json`, `cfg_string` for `--cfg`) is written **only if** the
confirm paired weighted diff has its 90 % bootstrap CI above 0 (stratified paired bootstrap, 10k resamples).

## How to run

```sh
PY=/home/deploy/robotics_hack/.venv/bin/python        # has modal 1.6.4 (the PATH modal 1.5.5 fails)
$PY tools/tune_teacher.py sets --salt tune-v2          # print the split
$PY tools/tune_teacher.py episode --task cov_nut_m30_pocket --seed 4288 --state noisyfx:1.0   # one local episode
# t3 (safety governor branch as --repo, v3 + v4 stand-ins, speed + finish + robust params, truth + cam noise)
$PY tools/tune_teacher.py run --backend modal --resample --repo /path/to/wt-34-safety-box \
    --pack configs/fastener_tasks_v3,configs/fastener_tasks_v4 --held-tasks 20 --salt tune-v3 \
    --states truth,cam:1.0 --space all --stop-penalty 20 --gens 12 --pop 24 --tune-seeds 2 --select-seeds 4 \
    --confirm-seeds 12 --public-confirm-seeds 32 --top-k 6 --max-containers 150 --max-usd 14 --out $RC_STORE/runs/tune/t3
$PY tools/tune_teacher.py report --out $RC_STORE/runs/tune/t3
```

- Same command again resumes (`state.json` + per-cfg row caches in `--out`).
- `--engine a4979fc` (default: the current pack, safety box on) | `f864e36` | `8eda78f` (sets RC_TOOL_MOUNT_YAW=0) |
  a path to an engine folder.
- `--repo DIR` tunes the teacher in another worktree (for example the safety-governor branch) without merging it
  here. rc/, tools/, configs/ and submission/teacher come from DIR; the tuner file comes from this branch.
- `--space` = a preset or a comma list. Presets: `robust` (default: align_tol_hole/pocket, align_steps_pocket,
  comply_gain, pocket_comply, flat_align_steps, verify_steps, max_attempts, rim_tries_cam, hover, release_margin,
  preshape_margin, centre_nut, v_fine), `speed` (v_fast, w_fast, v_near, carry_frac, carry_frac_bolt, transit_z,
  hover, release_wait, verify_steps, look_steps, flange_vmax), `finish` (centre_nut, align_steps_pocket,
  align_tol_pocket/hole, flat_align_steps, pocket_comply, release_margin, release_wait), `all` (the union: 23
  dims). Use `speed`/`all` only with `--repo` on the safety governor (PR #42, branch 34-safety-box): without it, a
  flange speed over 0.6 m/s on a4979fc is a protective stop.
- `--stop-penalty 20` (default): fitness = weighted points - 20 x protective stops (a hard constraint in
  practice). The override also needs 0 candidate stops on confirm.
- `--pack configs/fastener_tasks_v3,configs/fastener_tasks_v4` takes several packs. Packs are relative to `--repo`.
  For t3 the v4 pack (branch hidden-standins-v4) was copied untracked into the base worktree.
- `--states truth,cam:1.0` = camera-like noise after #36: NoisyTruthSource plus a 1.5-3 mm fixture/seat offset in a
  random direction. `noisyfx` is the pre-#36 5-7 mm fixture x offset.
- `--gens N` larger than a finished run extends it. The earlier select/confirm goes to `looks` in state.json. Each
  extension's confirm is another look at the same held-out set: count them.

## Cost (Modal, workspace hello-64176)

One container = 1 core and 2 GiB (~$0.063/h). Containers stay warm across generations.

- main teacher (no governor): a generation of 2,560-3,360 episodes takes **~60-150 s wall** with up to 150
  containers and costs **~$0.25-0.28** (~$0.0001 per episode). Modal billing matches the estimate: the t1 app
  billed $2.73 against an estimated $2.73.
- Safety-governor teacher (41e0cad), v3+v4: a generation of 25 cfgs x 248 episodes = 6,200 episodes takes **~7 min
  wall** and costs **~$0.75**. Episodes are slower with the governor and on longer tasks. Select (8 x 496) costs
  $0.54 and confirm (2 x 608) $0.26.

## Results (engine a4979fc; all numbers are a4979fc numbers)

Points are engine-v2 per episode, leaderboard-weighted (public 0.25, stand-ins 0.75). n = episodes, paired on
(task, seed, state). CI = 90 % paired bootstrap. No run is a pass.

| run | teacher / space / states | tune (in-sample) diff | select diff (fresh seeds) | **confirm diff (held-out tasks + seeds)** | stops (confirm, default / cand) |
|---|---|---|---|---|---|
| t1 | main 2b9c4a6, robust+transit (15 d), truth + noisy, fixed 160-ep tune set, 10 gens x 16 | +6.03 [2.87, 9.59], n=160 | +1.90 [-0.95, 5.23], n=160 | **+1.65 [-0.63, 4.00], n=256: no pass** | 94 / 90 of 256 |
| t2 | main 2b9c4a6, robust (14 d), truth + noisyfx, resampled, 10 gens x 20 | per-gen best adv +0.2 to +5.0 (noise level) | stopped before select (superseded by t3) | - | default 35-64 stops per 160 eps |
| t3 (look 1, after gen 1) | safety branch 41e0cad, all (23 d), truth + cam, v3+v4, 1 gen x 24 | +1.24 [-0.22, 2.81], n=248 | +1.03 [0.04, 2.04], n=496 | **-0.57 [-1.59, +0.42], n=608: no pass** | 0 / 0 of 608 |

Held-out confirm, t3 look 1 (n=608: public 128, held-out stand-ins 480):

| | weighted | public mean (success) | stand-ins mean (success) | steps on success |
|---|---|---|---|---|
| default (governor on) | 71.14 | 95.07 (1.000) | 63.17 (0.706) | 317 / 315 |
| candidate a1bf1237352d | 70.57 | 93.60 (0.977) | 62.90 (0.704) | 306 / 314 |

## Verdict: a null result. The tuner stays as infrastructure.

**On a4979fc with the safety governor (41e0cad), the default TeacherConfig is near a local optimum.** No tuned
config beats it on held-out tasks. The remaining loss is **success rate (~71 % on held-out stand-ins)**, not speed
or finish params. Points have to come from skills and perception (bore/hole/washer placements), not from
TeacherConfig values.

1. **Before the governor, protective stops dominate.** On main 2b9c4a6 + a4979fc, 37 % of confirm episodes ended in
   a protective stop (t1: 94/256; 71 speed:tcp, 12 plane:front, 11 plane:left), averaging 2 points each. No
   parameter moves that. The governor (PR #42) brings it to 0/608 on held-out tasks (t3).
2. **In-sample gains are selection noise.** t1's +6.0 on its fixed tune set falls to +1.65 [-0.63, 4.00] on
   held-out tasks. With per-generation resampling, the best-of-20 advantage per generation is +0.2 to +5, which is
   what noise alone gives. t3's held-out look is flat: -0.57 [-1.59, +0.42], n=608.
3. **The speed bonus is not where the points are here.** The default governor teacher already scores 95.1 per
   episode on the public tasks (128 held-out-seed episodes, 100 % success, ~317 steps). Stand-ins lose on success
   (0.706), not on steps.

The t3 extension to 12 generations was stopped in generation 2: its confirm would have been a second look at the
same held-out set, and the evidence above already says params are not the lever. No override JSON was written.

**Total Modal spend for this work: ~$8.80** (Modal billing for app rc-tune-teacher: $8.29 in complete hourly
buckets, plus the unbilled tail of the stopped extension; logged in the ops ledger).

Run dirs (state.json, per-cfg rows, logs): `/home/deploy/team/results/tune/a4979fc_t{1,2,3}`.

**When to rerun:** after a skill or perception change that moves success, or on a new engine. Start with
`--space finish` or `robust` plus `--resample`, and use a fresh `--salt` so the confirm set is unseen.
