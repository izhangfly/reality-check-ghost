"""Port the stand-in pack (configs/fastener_tasks, contestant-pack engine 742e99b) to the real-cell engine (pack
8eda78f): every part is grey PLA, so `material`, `distinct_materials` and material phrasings go; tasks that only
make sense by material are dropped; spawn regions move from the old layout (fixture at (0.66, 0.15), yaw 0) to the
new one (fixture at (0.594, 0.009), yaw -90 deg; parts on the fixture's -y side, in view of both tripods), reusing
the public tasks' regions.

    python tools/port_pack_v3.py            # writes configs/fastener_tasks_v3/
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "configs" / "fastener_tasks", ROOT / "configs" / "fastener_tasks_v3"

# old spawn centre -> new spawn centre. A, B, C are the new bolt_and_nut regions (small bolt, large bolt, nut);
# D sits between C and B, >= 18 cm from the others.
SLOTS = {(0.62, -0.15): [0.70, -0.15], (0.66, -0.37): [0.70, -0.34], (0.93, -0.2): [0.87, -0.07],
         (0.9, -0.36): [0.88, -0.27]}
JITTER = [0.025, 0.015]
DROP = {"cov_material_bolt", "cov_material_nut", "cov2_material_decoy_nut"}
NOTE = ("Stand-in hidden task (not organiser content), ported to the real-cell engine (grey PLA, fixture at -90 deg) "
        "by tools/port_pack_v3.py from the public parts package and engine schema.")


def port(doc: dict) -> dict | None:
    if doc["task_id"] in DROP:
        return None
    out = {k: v for k, v in doc.items() if k not in ("distinct_materials", "notes")}
    instr = [i for i in doc.get("instructions", []) if "{material" not in (i if isinstance(i, str) else i.get("text", ""))]
    if not instr:
        return None
    out["instructions"] = instr
    parts = []
    for p in doc["parts"]:
        q = {k: v for k, v in p.items() if k != "material"}
        sp = dict(q["spawn"])
        key = (round(sp["xy"][0], 2), round(sp["xy"][1], 2))
        if key not in SLOTS:
            raise ValueError(f"{doc['task_id']}: no new slot for spawn {key}")
        sp["xy"] = SLOTS[key]
        sp["jitter"] = JITTER
        q["spawn"] = sp
        parts.append(q)
    out["parts"] = parts
    out["notes"] = NOTE
    return out


def main() -> None:
    DST.mkdir(exist_ok=True)
    kept = dropped = 0
    for path in sorted(SRC.glob("*.json")):
        new = port(json.loads(path.read_text()))
        if new is None:
            dropped += 1
            continue
        (DST / path.name).write_text(json.dumps(new, indent=1) + "\n")
        kept += 1
    print(f"ported {kept}, dropped {dropped} -> {DST}")


if __name__ == "__main__":
    main()
