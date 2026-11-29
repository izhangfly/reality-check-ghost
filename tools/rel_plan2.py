"""Paired plan for the release-precision A/B (eval tooling, not for a PR). Arms: base, G, GU, H (see ARMS)."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rel_plan import tasks_of
ARMS = {"base": "", "G": "release_guided=true", "GU": "release_guided=true,release_unload=true", "H": "head_grasp_long=true"}
out, seed0 = sys.argv[1], int(sys.argv[2])
rng = random.Random(seed0); seed = seed0; jobs = []
def add(task, n, arms, prof_fn=lambda i: "wide" if i % 4 == 3 else "public"):
    global seed
    for i in range(n):
        seed += 1
        for a in arms:
            jobs.append([task, seed, False, ARMS[a], prof_fn(i), a])
for t in tasks_of(["over"]):
    add(t, 12, ["base", "G", "GU"])
m30 = [t for t in tasks_of(["bore"]) if "m30" in t] + [t for t in json.loads("[]")]
import glob
for pth in sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "configs/sweep/ps_mix/*.json"))):
    d = json.load(open(pth)); t = d["task_id"]
    if ("m30x100" in t and ("bore_bolt" in t or "through_bolt" in t)) or t in ("cov_bolt_m30_hole", "cov_bolt_through_washer"):
        add(t, 16, ["base", "H"])
for t in tasks_of(["pocket"]): add(t, 3, ["base", "G", "H"])
for t in tasks_of(["onbolt"]): add(t, 4, ["base", "G", "H"])
for t in tasks_of(["tray"]): add(t, 1, ["base", "G", "H"])
for task, n in (("bolt_and_nut_to_fixture", 32), ("bolt_to_tray", 16)):
    for _ in range(n):
        seed += 1
        for a in ("base", "G", "H"): jobs.append([task, seed, False, ARMS[a], "public", a])
groups = {}
for j in jobs: groups.setdefault((j[0], j[1]), []).append(j)
g = list(groups.values()); rng.shuffle(g)
jobs = [j for x in g for j in x]
Path(out).write_text(json.dumps(jobs))
from collections import Counter
print(len(jobs), Counter(j[5] for j in jobs))
