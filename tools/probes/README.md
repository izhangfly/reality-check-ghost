# Hidden-shape probe pack

12 tabletop task JSONs covering the engine's full goal-type surface, built to measure how hard each
plausible hidden-task shape is. All validate against `TableTask.from_json` on engine build 60b22ac
(spawn regions inside the clamped bounds; `visibility: public` so they never collide with the hidden
wire ids). Mount with `--task-packs` or load directly:

```python
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
task = TableTask.from_json(json.load(open("tools/probes/packs/probe_m24_to_hole.json")), default_visibility="public")
```

| Probe | Shape |
|---|---|
| probe_m24_to_hole / probe_m30_to_hole | bolt → bore_m24 / bore_m30 |
| probe_nut_m24 / probe_nut_m36 | nut → hex_m24 / hex_m36 pocket |
| probe_washer_over_bore | washer flat over a bore mouth |
| probe_bolt_through_washer | washer over bore, then bolt through it (ordered) |
| probe_washer_on_bolt | washer over a standing bolt (2.5 mm tolerance — tightest in the contest) |
| probe_bolt_standing_tray | bolt standing on its head in the tray |
| probe_two_nuts_ordered | two nuts into pockets, ordered |
| probe_nut_to_tray | nut into tray |
| probe_three_seats | three-goal combo |
| probe_fixture_swap | bolt+nut with spawn_swap |

Reference difficulty measured with krishnanefx's public scripted expert (truth state, governed,
seeds 0–3, engine 60b22ac): single bolt/nut seats 83–99 pts; nut-in-pocket 2/4 (hex yaw alignment);
standing-in-tray 1/4; washer shapes and ordered composites 0/4. See
`docs/` note in PR #90 for interpretation.
