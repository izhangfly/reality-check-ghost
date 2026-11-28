"""Census pack for the washer forms (#155): washer on a standing bolt, washer over a bore, bolt through a washer into
a bore. Our own stand-ins from the public parts package and task schema. Usage: gen_wf_census.py OUTDIR PROFILES_DIR"""
import json, random, sys, shutil
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
shutil.copytree(sys.argv[2], out / "profiles", dirs_exist_ok=True)
rng = random.Random(150)
BOLT = {"16": "bolt_m16x50", "24": "bolt_m24x70", "30": "bolt_m30x100"}
BN = {"16": "M16x50", "24": "M24x70", "30": "M30x100"}
CL = ["nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30"]
def spawn_b():
    return [round(rng.uniform(0.56, 0.84), 3), round(rng.uniform(-0.16, -0.10), 3)]
def spawn_w():
    return [round(rng.uniform(0.62, 0.84), 3), round(rng.uniform(-0.44, -0.20), 3)]
def part(pid, xy, pose=None, yj=180):
    s = {"xy": xy, "jitter": [0.035, 0.03], "yaw_deg": rng.choice([-135, -90, -45, 0, 45, 90, 135, 180]),
         "yaw_jitter_deg": yj}
    if pose: s["pose"] = pose
    return {"id": pid, "part": pid, "spawn": s}
def write(tid, desc, ins, parts, goals, ordered=False, clutter=2):
    d = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": ins,
         "description": "Stand-in (wf census, generated): " + desc, "parts": parts, "goals": goals, "ordered": ordered,
         "clutter": [{"part": c} for c in rng.sample(CL, clutter)],
         "notes": "Our own stand-in (not organiser content), generated from the public parts package and task schema."}
    import sys as _s
    _s.path[:0] = [".", "tools"]
    from tools.fastener_pack import _engine
    tt = _engine()
    for _ in range(400):
        try:
            tt.TableTask.from_pack(d, out)
            break
        except (ValueError, KeyError, TypeError) as exc0:
            exc = exc0
            for q in d["parts"]:
                q["spawn"]["xy"] = spawn_b() if "bolt" in q["id"] else spawn_w()
    else:
        print(f"skip {tid}: {exc}")
        return
    (out / f"{tid}.json").write_text(json.dumps(d, indent=1))
# A: washer on a standing bolt
for w, b in [("16", "16"), ("20", "16"), ("33", "24"), ("33", "30")]:
    wp, bp = f"washer_m{w}", BOLT[b]
    ins = [f"Slide the M{w} washer over the shank of the {BN[b]} bolt.",
           f"Put the {w} mm washer onto the M{b} bolt, around its shank.",
           f"Thread the M{w} washer onto the {BN[b]} bolt so it rests on the head."]
    write(f"wf_on_w{w}_b{b}", f"{wp} -> on standing {bp}", ins,
          [part(bp, spawn_b(), {"standing": 1}, 90), part(wp, spawn_w())], [{"part": wp, "on": bp}])
# B: washer over a bore
for w, b in [(w, b) for w in ("12", "16", "20", "33") for b in ("16", "24", "30")]:
    wp = f"washer_m{w}"
    ins = [f"Place the M{w} washer over the hole for the M{b} bolt.",
           f"Lay the {w} mm washer flat over the M{b} hole.",
           f"Put the M{w} washer flat on top of the hole for the M{b} bolt."]
    write(f"wf_over_w{w}_b{b}", f"{wp} -> bore_m{b}", ins, [part(wp, spawn_w())], [{"part": wp, "seat": f"bore_m{b}"}],
          clutter=3)
# C: bolt through a washer into a bore
for b, w in [(b, w) for b in ("16", "24", "30") for w in ("16", "20", "33")]:
    wp, bp = f"washer_m{w}", BOLT[b]
    ins = [f"Put the M{w} washer over the hole for the M{b} bolt and push the {BN[b]} bolt through the washer into the hole.",
           f"Lay the {w} mm washer over the M{b} hole, then insert the M{b} bolt through it into the hole."]
    write(f"wf_thru_b{b}_w{w}", f"{wp} -> bore_m{b}; {bp} -> bore_m{b} through {wp} (in order)", ins,
          [part(wp, spawn_w()), part(bp, spawn_b(), {"lying": 2, "leaning": 1})],
          [{"part": wp, "seat": f"bore_m{b}"}, {"part": bp, "seat": f"bore_m{b}", "on": wp}], ordered=True, clutter=1)
print(len(list(out.glob("*.json"))))
