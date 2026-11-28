# Judged-like suite v1 (JLV1) and the hidden-likelihood score (HLS)

The selection yardstick from now on. JLV1 is a stand-in suite: our own hidden-like tasks (hl1, plus the new jl1
pack) and the two public tasks. It is mounted and run the way the judged plan runs it (4 reps per task, 1 of them
on the eval profile). HLS is a weighted estimate of the leaderboard's hidden mean computed from those per-episode
rows.

Inputs: public rules, engine code and our own stand-ins. The leaderboard contributes one aggregate number per
scored submission (its mean over the hidden tasks, logged in `results/jlv1_anchors.jsonl`). We never read, store
or reason about per-id hidden scores (contestants/RULES.md:57-58).

Code: `tools/judged_like.py` (logic), `tools/eval_suite_fastener.py jl-*` (CLI), `tools/gen_standins_jl.py` (the
jl1 pack), `tools/eval_suite_modal.py --jobs` (fan-out). Config: `configs/judged_like_v1/`. Tests:
`tests/test_judged_like.py`.

## Usage

```bash
export RC_ENGINE=/home/deploy/team/pack-60b22ac/x/reality-check-practice/engine   # 60b22ac or later
# (re)build the packs after changing a source pack or a profile; --validate runs the engine's episode draw
python tools/eval_suite_fastener.py jl-build --engine $RC_ENGINE --validate

# one decision = one round; every arm of the decision runs in the same round (same fresh seeds)
python tools/eval_suite_fastener.py jl-run --round r1 --arm champ --repo /home/deploy/team/wt-main \
    --weights /home/deploy/team/weights-X --tier quick --engine $RC_ENGINE --modal-profile jellyfishbound
python tools/eval_suite_fastener.py jl-run --round r1 --arm cand  --repo /home/deploy/team/wt-cand \
    --weights /home/deploy/team/weights-Y --tier quick --engine $RC_ENGINE --modal-profile jellyfishbound
# the final-day slice (gate between near-equal candidates; needs the PR #20 perturb layer in the arm's tree,
# otherwise add --perturb none)
python tools/eval_suite_fastener.py jl-run --round r1f --arm champ ... --tier final

# score: one file gives HLS / P1 / P2 / projected total; two files add the paired deltas and the decision
python tools/eval_suite_fastener.py jl-score results/jlv1_r1_champ.jsonl results/jlv1_r1_cand.jsonl \
    --final results/jlv1_r1f_champ.jsonl results/jlv1_r1f_cand.jsonl --tilts --json results/jlv1_r1_decision.json
python tools/eval_suite_fastener.py jl-retire --round r1          # after the decision
python tools/eval_suite_fastener.py jl-anchor --artifact "#NN ..." --round r1 --hls 51.0 --lb-hidden 49.0 --lb-total 60.1
```

`jl-run --dry-run` prints the plan without launching anything. A run stages the arm's tree with this suite's code
and packs laid over it under `/tmp/jlv1-stage/<round>_<arm>`, so all arms run the same suite and nothing is
written into a tree while Modal uploads it. It launches one Modal app per pack (`RC_MODAL_APP=jlv1-<round>-<arm>-<pack>`),
retries on the app-create rate limit, and merges the pack outputs into `results/jlv1_<round>_<arm>.jsonl` (each
row carries `round`, `arm`, `pack`, `eval_variant`, `set`, `jl_tier`). It writes a `.json` summary next to that
file. GPU defaults to `RTX-PRO-6000,L40S` (`--gpu`). Run `ops budget check` before each job; jellyfishbound spend
goes in `/home/deploy/team/jf_budget.jsonl`.

The old `score` path (likelihood bands from fastseat/tasks/likelihood.py) is superseded for selection: it gave
material-ref and 3-goal tasks a "bit harder" bump, and the public rules exclude both.

## Weighting (HLS)

**1. Exclusions** (weight 0; also dropped from the JLV1 packs):

| rule | source | hl1 tasks hit |
|---|---|---|
| n_goals >= 3 | RULES: n = 1 or 2 placements | 4 (tr061, tr113, tr124, tr132) |
| a material or colour word in any phrasing | RULES: never by colour or material; every part is grey PLA | 0 |
| leaning / on-edge washer, on-edge bolt, bolt clutter | engine START_POSES, parse_clutter | 0 (the engine refuses them) |
| loose-fit goal (a bolt or nut in a seat of another size) | public phrasing "the hole that matches its size"; the b&n description | 1 (tr019: M24 bolt in the M30 hole) |
| nudge blocks | no effect on engine 8eda78f and later | not modelled; no JLV1 profile has one |

**2. Cells.** Every task falls in exactly one cell. The mass column is the target task mass.

| cell | definition | mass |
|---|---|---|
| T1 | 1 goal, tray only (lying or standing; bolt, nut or washer) | 0.10 |
| S1 | 1 goal, bolt to bore or nut to hex pocket | 0.25 |
| W1 | 1 goal, washer over a hole or washer on a standing bolt | 0.10 |
| M2 | 2 goals, unordered, no washer-fixture form (the public b&n archetype) | 0.28 |
| O2 | 2 goals, ordered, no washer form | 0.12 |
| K2 | 2 goals with a washer-fixture form | 0.15 |

Implied marginals: 1 goal 0.45, 2 goals 0.55; a washer-fixture goal 0.25; ordered about 0.18-0.20.

**3. Rake inside the cells** (IPF, 300 iterations, cells held at their targets): a decoy is present 0.45 of the time,
and nut_m36 (as a goal part or the hex_m36 seat) 0.30.

**4. Base multipliers** (applied before the rake): a task with a part spawning outside the public envelope
(x < 0.62, x > 0.92 or y > -0.03, task-file coordinates) gets x0.5. Every jl1 task is inside the envelope (x1.0).
Each rep weighs 1 / (reps of its task).

**5. Profile mass** (judged plan: 3 public : 1 eval rep per task): public 0.75; eval 0.25, split eval_w20 0.15 and
eval_c35 0.10. Legacy rows that carry a single eval profile get the whole 0.25. Tier C (noise, blur, table_z,
stress, tripod rotation above 3 deg, light outside 0.6-1.5, any `--stress`/`--perturb` row) gets 0 in HLS and is
reported separately as robustness.

**6. Projected total** = (P1 + P2 + 6 x HLS) / 8. P1 and P2 are the judged-like public block: within each task,
0.75 public : 0.25 eval (eval 0.6 w20 / 0.4 c35), with bolt_to_tray's two variants (seed % 2) weighted equally.

The bootstrap resamples task clusters (B=2000) to give a 90% CI. ESS = 1 / sum(w^2).

## Calibration (aggregate anchor only)

These rows are the #41 equivalent: `hl_runs/hl1_cam.jsonl`, kestrel eb4a01b, engine f864e36, camera path, n=305
reps on 156 hl1 tasks. hl1 is stand-in, training-type data. All numbers come from `jl-score ... --tilts`.

| | value | leaderboard (aggregate) | residual (LB - ours) |
|---|---|---|---|
| HLS, full rules | **44.2, 90% [38.1, 50.4]**, ESS 127 (18 reps excluded, 200 off-envelope) | hidden mean 44.5 (16 reps, about +-17) | **+0.3** |
| HLS, prototype rules (3-goal and material only) | 44.1 [37.9, 50.3]: reproduces the scratchpad prototype exactly | | +0.4 |
| projected total (110.5 + 59.4 + 6 x 44.2) / 8 | **54.4** | 54.64 | **+0.2** |

Sensitivity on the same rows:

| change | HLS |
|---|---|
| none (as above) | 44.2 |
| no envelope down-weight | 42.3 |
| hard tilt (T1 .06, S1 .20, W1 .12, M2 .30, O2 .14, K2 .18) | 40.0 |
| easy tilt (T1 .15, S1 .32, W1 .08, M2 .27, O2 .08, K2 .10) | 49.8 |
| eval share 0 | 49.3 |
| eval share 1.0 | 29.1 |

Every variant fits the anchor within its noise (one leaderboard hidden aggregate is 16 reps, about +-17), so the
weights are **not** refitted to 44.5. Change them only from the slope of paired submission deltas: log every scored
artifact with `jl-anchor` (HLS next to its leaderboard aggregate hidden mean and total). After two or more anchors,
`jl-anchor` prints the mean residual and the dLB/dHLS slope. Seed row: #41, HLS 44.2, LB hidden 44.5, total 54.64.

## Reweighted current candidates

These are hl1 camera-path rows, n=305 each (229 public / 76 eval reps). We have looked at these stand-in tasks
many times, so every number in this section is **training-type data**, not unseen evidence.

| run | rows | engine | raw | HLS [90% CI] | weighted success | eval share 0 / 1 |
|---|---|---|---|---|---|---|
| #41-equivalent (main, kestrel eb4a01b) | hl_runs/hl1_cam.jsonl | f864e36 | 43.0 | 44.2 [38.1, 50.4] | 0.48 | 49.3 / 29.1 |
| main + #42 governor | results/g42_hl1_cam.jsonl | 60b22ac | 41.9 | 42.9 [35.8, 49.9] | 0.46 | 48.0 / 27.4 |
| #42 + #36 + det_real_v3 | results/g42p36v3_hl1_cam.jsonl | 60b22ac | 57.3 | **56.2 [51.4, 61.6]** | 0.61 | 57.4 / 52.9 |
| main without the governor | hl_runs/a49_cam.jsonl | a4979fc | 24.7 | 28.5 [21.8, 35.7] | 0.30 | 32.6 / 16.5 |
| #42 stressed (tier C) | results/g42s_hl1_cam_stress.jsonl | 60b22ac | 2.3 | tier C 1.7 (not HLS) | | |
| truth path, main | hl_runs/hl1_truth.jsonl | f864e36 | 89.3 | 89.8 [87.9, 91.6] | 0.985 | |
| truth path, #42 | results/g42_hl1_truth.jsonl | 60b22ac | 88.6 | 88.1 [85.5, 90.5] | 0.971 | |

Paired (task-cluster bootstrap, 90%, same tasks and seeds):

- #36+v3 minus #42: dHLS **+13.4 [+7.1, +19.4]** (n=305).
- #42 minus main: dHLS -1.4 [-5.2, +2.5]. The governor costs about 0.
- The hard and easy tilts keep #36+v3 about 13-14 points ahead (52.9 vs 38.6 hard; 60.9 vs 48.3 easy).

Per-cell HLS, #42 -> #36+v3: T1 93.5 -> 99.0, S1 58.3 -> 69.9, W1 19.5 -> 69.1, M2 31.1 -> 39.8, O2 44.6 -> 51.5,
K2 19.9 -> 30.7. The remaining loss is in M2 (0.28 of the mass, only 56 reps, mostly off-envelope) and K2. jl1 was
built to fill M2.

Projected total for #36+v3: P1 107.7 and P2 78.7 come from the #42 bot's public-profile rows
(`results/g42_public_cam_s800-815.jsonl`, n=16 each), not from #36+v3, giving (107.7 + 78.7 + 6 x 56.2) / 8 =
**65.4**. With the leaderboard-like b&n of 59.4 the total is 63.0. The paired run does not check dP2 (no public rows
for #36+v3), so `jl-score` reports `promote: false, unchecked: [dP2, final_slice]`. The recommendation stands:
promote #42+#36+det_real_v3, then confirm it on a fresh JLV1 quick round that includes jl1 and public b&n (32
reps). The #62 teach flag has no hl1 rows, so it needs one paired quick round before it is stacked.

## The suite

**Packs.** `jl-build` writes them; the engine mounts one eval profile per pack directory.

| pack | tasks | profile |
|---|---|---|
| build/jlv1_w20 | 151 rule-valid hl1 + 46 jl1 | eval_w20 + eval-only phrasings and clutter for every task (incl. the 2 public) |
| build/jlv1_c35 | same | eval_c35, same phrasings and clutter |
| build/jlv1_realcell_bright | none (public tasks only) | realcell_bright |
| build/jlv1_realcell_dim | none | realcell_dim |

`meta/cells.json` holds each task's cell, its decoy / nut_m36 / off-envelope tags, its base multiplier and the
dropped tasks with their reasons. Validation of every pack on engine 60b22ac: every task loads, and 4 seeds x
{eval, public} go through the engine's own episode draw (layout, eval clutter, eval phrasings and their
conditions). Result: **0 errors**, 1592 draws for each of the w20 and c35 packs, 16 for each realcell pack.

**Profiles** (`configs/judged_like_v1/profiles/`; none has a nudge field):

| profile | fixture | tripods | light I / K | clutter | rooms |
|---|---|---|---|---|---|
| eval_w20 | +-6 cm / +-20 deg | 2.5 cm / 2.5 deg | 0.75-1.25 / 4300-7200 | max 3, touching | all 4 |
| eval_c35 | +-6 cm / +-35 deg (engine ceiling) | 4 cm / 3 deg | 0.65-1.35 / 4000-7500 | max 4, touching | all 4 |
| realcell_bright | nominal | 3 cm / 3 deg | 1.15-1.45 / 5800-7000, ambient 1.0-1.2 | max 1 | real_cell |
| realcell_dim | nominal | 3 cm / 3 deg | 0.55-0.8 / 3200-4300, ambient 0.7-0.9 | max 1 | real_cell |

Eval-only phrasings: 8 per task (or per variant, keyed `task#i`), including bolt_to_tray and
bolt_and_nut_to_fixture. They name parts by kind and size (smaller/larger/shorter/longer, smallest/largest) or by a
conditioned `nearest:<id>:tray|robot` phrase, never by M-number; a washer's seat may be named relatively ("the
largest hole", "the hole that matches the bolt"). They never repeat a phrasing from the task's own pool. Four hl1
tasks have two identical goal-kind parts (tr003, tr017, tr033, tr035), so they cannot be named by size, and they
keep their own pools. Eval clutter: nut_m12, nut_m20, washer_m16, washer_m20 and washer_m33, minus any kind the
task's parts have (so "the nut" or "the smaller washer" stays unambiguous), at most 4.

**Seeds and rounds.**

- `seed = sha256("jlv1|round|task|rep")[:4] & 0x7fffffff`. For a task with variants, the seed's residue is set to
  rep % count, so the reps cover the variants evenly; the engine plays variant = seed % count.
- Hidden-like tasks get 4 reps: the eval rep is argmin_i sha256("eval|round|task|i"), and its pack is w20 when
  sha256("var|round|task") mod 10 < 6, else c35.
- Public tasks get 16 (quick) or 32 (full) reps, a quarter of them eval, split 0.6 w20 / 0.4 c35.
- The final tier uses its own seed prefix: 64 reps per public task, all on the eval profile, 2/3 bright and 1/3 dim.
- `configs/judged_like_v1/rounds.jsonl` is append-only, one row per change: {round, purpose: select|debug, arms,
  tier, engine, created_utc, retired}.
- jl-run refuses to start a new arm in a retired select round, to mix tiers or engines in one round, and to use any
  seed already present in `results/*.jsonl` or `hl_runs/*.jsonl` (the round's own files excepted).

| tier | contents | episodes per arm |
|---|---|---|
| quick | up to 16 tasks per cell (jl1 first in M2 and S1, then in-envelope, then by hash): 90 tasks x 4 + 2 public x 16 | 392 |
| full | 151 hl1 + 46 jl1 = 197 tasks x 4 + 2 public x 32 | 852 |
| final | 2 public x 64, realcell bright/dim, eval profile, PR #20 perturbations | 128 |

**Labels.** hl1 numbers are always "stand-in / training-type". jl1 numbers count as "jl1 first look" only in the
first select round that ran them (from the registry); after that they are training-type too. `jl-score` prints the
label next to every set.

**Outputs of jl-score.**

- HLS with its 90% CI and ESS, the raw mean and the weighted success rate.
- Mean and n per cell, per profile group (public / eval_w20 / eval_c35) and per set (hl1 / jl1).
- The judged-like P1 and P2, and the projected total.
- Failure classes (`zero_progress_class`), protective stops by limit, act_max p95 and the error count.
- Tier C, reported separately.
- The final-day slice: success per task and pooled with Wilson 90% CIs, bright vs dim.
- Paired mode: dHLS, dP1, dP2 and dTotal with 90% CIs (task clusters for HLS, reps for P), dFinalSucc, and the
  decision.

**Decision rule** (promote B over A; all three must hold, and an unchecked item blocks):

1. dHLS 90% lower bound > 0 (on full, or on quick with a re-check on full).
2. dP2 > -5.
3. Final-day slice: pooled success may not drop by more than 10 pp with the 90% CI fully below 0.

When two candidates are within 3 projected-total points, prefer the one with the higher final-slice success.

## jl1 stand-ins (configs/fastener_tasks_jl1, tools/gen_standins_jl.py)

46 tasks, written from public conventions only. Cells: M2 30, S1 8, O2 4, K2 2, W1 2.

| family | n | what |
|---|---|---|
| F1 | 16 | M2 public-like: bolt to bore + nut to pocket, 8 size combos ({m16, m24x70, m30x100} x {m24, m30, m36} minus the public m16+m30, incl. m30 bolt + m36 nut), each with a decoy bolt and with a decoy nut |
| F2 | 6 | M2 seat + tray: one part to its seat, the other to the tray (two with a standing bolt in the tray) |
| F3 | 6 | M2 same-type sort: bolt+bolt (16/24, 24/30, 16/30), nut+nut (24/36, 30/36, 24/30) |
| F4 | 4 | O2 ordered, nut first then bolt: (36,24), (24,30)+decoy, (30,16), (36,30)+decoy |
| F5 | 2 | M2 with 2 seed-parity variants that swap which bolt is the goal |
| F6 | 8 | S1 unused seats: nut36 / nut24 with an M30 decoy nut (on-edge 5:5 and 7:3), bolt24 / bolt30 with a decoy bolt (2:1:1 and 1:1:1) |
| F7 | 4 | K2 bolt through washer_m33 into bore 30 / 24; W1 washer_m33 onto a standing M30 / M24 bolt |

Conventions:

- Parts spawn at the public anchors. Jitter starts at 0.045 x 0.028 and shrinks only as far as the engine's no-touch
  rule requires.
- Start poses follow the public weights; decoys always lie flat.
- Each task gets 8 phrasings: the first unconditional, at most one with an M-number, no material words.
- Decoys have `not_in` covering every hole or pocket.
- spawn_swap is set on half of the tasks that have a same-kind pair.

Before writing a task, the generator checks:

- TableTask.from_pack loads it on 60b22ac.
- It breaks none of the rule exclusions.
- It lies inside the envelope.
- It has 6-9 phrasings.
- 16 engine episode draws pass.

The generator refuses to write the pack if any task fails, and no task is dropped for being hard.

Truth-path smoke (`results/jl1_truth_smoke.jsonl`): 1 rep for each of the 46 jl1 tasks plus the 2 public tasks,
alternating the public and eval_w20 profiles, run on Modal CPU (jellyfishbound, 82 s, about $0.1). The tree was this
branch's base, which predates the #42 safety governor. Result: 34/48 successes, mean 63.7 points, **0 setup or
runtime errors**. All 14 failures are protective stops (10 speed:tcp, 4 safety-box planes), the known class for
pre-governor trees, and public b&n fails the same way. No task is broken. These are smoke numbers, never a
score.

## Not done here (follow-ups)

- Final-day slice additions (a)-(d): a fixed wrist-camera rotation, hazard-tape / glare / person overlays,
  corrupting the goal images the same way, and 4-7-step stale bursts. They need the PR #20 perturbation layer
  (branch teacher-stress), which is not on this branch. Today the final tier passes the manifest's PR #20 spec
  through `--perturb`; trees without that layer need `--perturb none`.
- Real-image perception check on HF w3joe/reality-check-dataset (parity split; calibrate wrist_rot / exposure once,
  then report only). Not run.
- Pipeline-lane follow-ups for their owners: fastseat/tasks/likelihood.py should drop material_only_ref /
  restricted_materials as bump elements and give n_goals >= 3 weight 0; the CLAUDE.md bit_harder band text should
  drop "material refs"; the hl1 meta tag uses_material_phrasing is stale (true on tasks with no material words);
  hl1 profiles/eval.json should drop its nudge block. JLV1 does not read any of these, so its numbers are already
  right.
- Optional: add 2 F1 tasks, 1 F6 nut task, 1 F6 bolt task and eval phrasings to champion_gate/standins.
