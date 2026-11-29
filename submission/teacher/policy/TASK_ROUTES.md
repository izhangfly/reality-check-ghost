# Task routes: settings per `task_id`

Organisers' rule (contestant pack, `contestants/RULES.md`, lines 72-73):

> Hidden tasks reach your policy under anonymous ids `"1"`–`"4"`. You may branch on `task_id`, but do not
> try to learn hidden task names or contents.

So the table below may hold settings per id. It must not hold, and nobody should write down, what an id "is".

## Our table

`policy/task_routes.py` reads one JSON object, first found of: env `RC_TASK_ROUTES` (a JSON string or a file path),
`<weights>/task_routes.json`, `policy/task_routes.json`. No table = every task runs the plain `TeacherConfig()`.

```json
{
  "default": {},
  "routes": {
    "bolt_to_tray":            {"carry_blend": true},
    "bolt_and_nut_to_fixture": {"release_part_gap": 0.006},
    "1": {},
    "2": {},
    "3": {},
    "4": {}
  }
}
```

- Keys under a task are `TeacherConfig` field names; values must have the field's kind (bool / int / float / str).
- `default` applies to every task, the task's entry on top. An id with no entry and an empty `default` gets no
  overrides (identical to no table).
- A wrong name or kind is dropped with a `[ghost] task routes:` line on stdout; it never raises.
- The entries above are examples of the shape, not measured choices. `release_part_gap` exists only on a build
  that includes `rr-sim2real-release-gap`; on other builds it is dropped with a log line.
- Optional `"real": {...}` entry: applied on top of both when the episode's first joint reading is near the home
  pose but not exactly on it (`start_looks_real`: the simulator starts exactly at home, a real arm's encoders do
  not; bounds `real_exact` 3e-6 rad and `real_near` 0.05 rad, both settable in the table). With no `real` entry the
  test is not even run. NOT yet checked against the engine's actual step-0 reading: before relying on it, confirm
  one `[ghost] task routes: start reading says simulator` line in a sim run.
- Not routable: settings read from the environment at import (module-level `RC_*` constants, perception).

How to fill it: (1) for each task id take the per-task column of the judged / matrix A/B for each candidate flag;
(2) put a flag under an id only where its own A/B on that id is positive beyond noise, otherwise leave it out;
(3) rebuild, run `pytest tests/test_teacher_task_routes.py` and the build selftest, and check the
`[ghost] task routes from ...` line appears once in the run log.

## How Sim2Real Squad (Team 22) structured theirs, for reference

`abyyworld/sim2real-squad-policy`, `bank/routes.json` at `af79f5d` (their last push, 29 Nov 10:52 UTC). They route
whole copies of the policy ("trees"), not settings: the manifest entry point is `bank.router:BankPolicy`, which on the
first non-warm-up observation looks up `task_id`, imports that tree's `policy.sim2real:Sim2RealPolicy`, sets the
per-task environment variables, and falls back to a second tree if the first fails to load.

```json
{
  "entry": "policy.sim2real:Sim2RealPolicy",
  "trees": {"A": "tree_a", "B": "tree_b", "EMIN22": "tree_emin22", "V3K": "tree_v3k",
            "CMINAR": "tree_cminar", "DAR": "tree_dar"},
  "default": "CMINAR",
  "routes": {"bolt_to_tray": "CMINAR", "bolt_and_nut_to_fixture": "DAR",
             "4": "A", "1": "B", "2": "EMIN22", "3": "V3K"},
  "env": {"bolt_to_tray": {"RC_REAL_MODE": "auto"},
          "bolt_and_nut_to_fixture": {"RC_REAL_MODE": "auto", "RC_FLAT_PRESS": "0"}},
  "fallback": {"bolt_to_tray": "A", "bolt_and_nut_to_fixture": "A",
               "4": "B", "1": "A", "2": "B", "3": "B", "*": "A"}
}
```

Differences: theirs can route anything (six code trees, ~6x the repo); ours routes `TeacherConfig` fields only and
has no fallback tree (a bad entry is dropped and the default config runs).
