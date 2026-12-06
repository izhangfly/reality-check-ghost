"""Build the teacher-line submission repo: copy `submission/teacher/` to an output folder (the separate public GitHub
repo the judge clones), vendor the judge-time teacher modules from `rc/oracle/` into its `ghost/` package, and check
that nothing in it imports the simulator or this monorepo.

    python tools/build_teacher_submission.py --out $RC_STORE/build/teacher_submission
    python tools/build_teacher_submission.py --out ../ghost-teacher-submission --selftest

Vendored modules (`VENDOR`): the teacher's engine-free runtime files, once they exist (the skills reading
`FastenerState` + `RuntimeView`). Missing ones are skipped with a note, so the build works before they land.
The check fails the build on any `import rc`/`from rc.`, `mujoco`, `rc_engine` or network client import.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "submission" / "teacher"
ORACLE = ROOT / "rc" / "oracle"
# rc/oracle file -> ghost/ file. Relative imports between vendored files keep working because names are kept.
VENDOR = {
    "rc/oracle/fastener_state.py": "fastener_state.py",
    "rc/oracle/fastener_geom.py": "fastener_geom.py",
    "rc/oracle/fastener_arm.py": "fastener_arm.py",
    "rc/oracle/fastener_safety.py": "fastener_safety.py",
    "rc/oracle/fastener_teacher.py": "fastener_teacher.py",
    "rc/planner/fastener_planner.py": "planner.py",
    "rc/perception/fastener_source.py": "perception/__init__.py",
    "rc/perception/sam3_washer.py": "perception/sam3_washer.py",
    "rc/seatcheck/model.py": "perception/seatcheck.py",
}
# Whole folders (Ian's perception): source dir -> ghost/ dir. ghost/perception is put on sys.path by the policy so
# `import vlm_local` resolves to the vendored copy. Licence files travel with the code they cover.
VENDOR_DIRS = {
    "submission/fastener_v3/vlm_local": "perception/vlm_local",
}
# Not needed by perception (v3's own skills, VLM planner, remote backends with network clients): left out.
VENDOR_DIR_EXCLUDE = {"backends.py", "llm_planner.py", "plan.py", "policy.py", "controller.py", "finisher.py",
                      "skills_v2.py"}
VENDOR_FILES_RAW = {          # copied byte for byte (no header): licences
    "submission/fastener_v3/LICENSE": "perception/LICENSE",
    "submission/fastener_v3/NOTICE": "perception/NOTICE",
}
FORBIDDEN = re.compile(r"^\s*(import|from)\s+(rc(\.|\s)|rc_engine|mujoco|requests|httpx|urllib\.request)", re.M)
SKIP = {"__pycache__", ".pytest_cache", ".DS_Store"}


def build(out: Path) -> list[str]:
    notes = []
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SRC, out, ignore=lambda d, names: [n for n in names if n in SKIP or n.endswith(".pyc")])
    for src, dst in VENDOR.items():
        p = ROOT / src
        if p.is_file():
            head = f'# Vendored from {src} by tools/build_teacher_submission.py. Do not edit here.\n'
            (out / "ghost" / dst).parent.mkdir(parents=True, exist_ok=True)
            (out / "ghost" / dst).write_text(head + p.read_text())
            notes.append(f"vendored {src} -> ghost/{dst}")
        else:
            notes.append(f"skip {src} (not present yet)")
    notes += _copy_dirs(out / "ghost")
    bad, lazy = check_imports(out)
    notes += [f"note: lazy (function-level) import, never run by the policy: {x}" for x in lazy]
    if bad:
        raise SystemExit("forbidden judge-time imports:\n  " + "\n  ".join(bad))
    return notes


def check_imports(root: Path) -> tuple[list[str], list[str]]:
    """Module-level imports of the simulator, this monorepo or a network client are errors; the same inside a
    function (sim-only helpers such as TruthSource) are listed as notes."""
    import ast
    bad, lazy = [], []
    for py in root.rglob("*.py"):
        if "examples" in py.parts or "scripts" in py.parts:
            continue
        tree = ast.parse(py.read_text())
        top = set(id(n) for n in tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                if FORBIDDEN.match(f"import {name} "):
                    where = f"{py.relative_to(root)}:{node.lineno}: {name}"
                    (bad if id(node) in top else lazy).append(where)
    return bad, lazy


def sync() -> list[str]:
    """Refresh the vendored copies inside the repo's submission/teacher/ghost/ (commit them with the change)."""
    notes = []
    for src, dst in VENDOR.items():
        p = ROOT / src
        if p.is_file():
            head = f'# Vendored from {src} by tools/build_teacher_submission.py --sync. Do not edit here.\n'
            (SRC / "ghost" / dst).parent.mkdir(parents=True, exist_ok=True)
            (SRC / "ghost" / dst).write_text(head + p.read_text())
            notes.append(f"synced {src} -> submission/teacher/ghost/{dst}")
    notes += _copy_dirs(SRC / "ghost")
    return notes


def _copy_dirs(ghost: Path) -> list[str]:
    notes = []
    for src, dst in VENDOR_DIRS.items():
        p = ROOT / src
        if p.is_dir():
            if (ghost / dst).exists():
                shutil.rmtree(ghost / dst)
            shutil.copytree(p, ghost / dst, ignore=lambda d, names: [
                n for n in names if n in SKIP or n.endswith(".pyc") or (Path(d) == p and n in VENDOR_DIR_EXCLUDE)])
            notes.append(f"copied {src}/ -> ghost/{dst}/")
    for src, dst in VENDOR_FILES_RAW.items():
        p = ROOT / src
        if p.is_file():
            shutil.copy2(p, ghost / dst)
            notes.append(f"copied {src} -> ghost/{dst}")
    return notes


def build_weights(src: Path, out: Path) -> None:
    """The judged /weights layout the package reads: perception/detector.pt + classes.json (+ cell.json for the
    real-cell engine only), with the detector's licence files next to it (organiser weights: AGPL-3.0)."""
    need = ["perception/detector.pt", "perception/classes.json"]
    extra = ["perception/cell.json", "perception/statehead.ts", "perception/statehead.json",
             "perception/seatcheck.pt", "perception/seatcheck.json", "LICENSE", "NOTICE.md"]
    if (src / "sam3").is_dir():
        # A staged combined snapshot includes the offline processor and its distribution notices.
        need.extend(f"sam3/{name}" for name in (
            "model.safetensors", "config.json", "processor_config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "LICENSE", "NOTICE.md"))
        extra.extend([".gitattributes", "README.md", "LICENSES.md", "MANIFEST.json", "upstream/kestrel-loop-README.md"])
    missing = [n for n in need if not (src / n).is_file()]
    if missing:
        raise SystemExit(f"weights source {src} lacks {missing}")
    out.mkdir(parents=True, exist_ok=True)
    for n in need + extra:
        if (src / n).is_file():
            (out / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / n, out / n)
            print(f"weights: {n}")
    print("weights layout ready at", out, "(upload as a public, ungated HF model repo)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--sync", action="store_true", help="only refresh the vendored copies in submission/teacher/ghost")
    ap.add_argument("--selftest", action="store_true", help="run the starter selftest in the built folder")
    ap.add_argument("--weights", default="", help="weights dir for the selftest (detector snapshot)")
    ap.add_argument("--weights-out", default="", help="also lay out the HF model repo (= /weights) here from --weights")
    a = ap.parse_args()
    if a.sync or not a.out:
        for n in sync():
            print(n)
        if not a.out:
            return
    out = Path(a.out).resolve()
    for n in build(out):
        print(n)
    print("built", out)
    if a.weights_out:
        build_weights(Path(a.weights), Path(a.weights_out))
    if a.selftest:
        cmd = [sys.executable, "scripts/selftest.py"] + (["--weights", a.weights] if a.weights else [])
        r = subprocess.run(cmd, cwd=out, capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-800:])
        if "ALL PASS" not in r.stdout:
            raise SystemExit("selftest did not pass")


if __name__ == "__main__":
    main()
