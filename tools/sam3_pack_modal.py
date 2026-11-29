"""One bounded SAM 3 GPU probe on the judges' pinned image, outbound network blocked.

Set SAM3_PACK_DIR to the local staged /weights/sam3 folder, or set SAM3_PACK_VOLUME
and SAM3_PACK_VOLUME_PATH to an existing private Modal Volume and its SAM 3 subfolder.
Run `modal run tools/sam3_pack_modal.py`. Optionally provide --frame and --box (x0,y0,x1,y1).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
PROBE = "/opt/sam3-probe"
MODEL = "/weights/sam3"
JUDGED_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99"
LOCAL_DIR = os.environ.get("SAM3_PACK_DIR")
VOLUME_NAME = os.environ.get("SAM3_PACK_VOLUME")
VOLUME_PATH = os.environ.get("SAM3_PACK_VOLUME_PATH")
GPUS = os.environ.get("SAM3_PACK_GPU", "RTX-PRO-6000,L40S").split(",")
app = modal.App("ghost-sam3-washer-probe")
image = (modal.Image.from_registry(JUDGED_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
         .add_local_file(ROOT / "tools/sam3_pack_probe.py", f"{PROBE}/probe.py")
         .add_local_file(ROOT / "rc/perception/sam3_washer.py", f"{PROBE}/sam3_washer.py"))
volume_mounts = {}
if VOLUME_NAME and VOLUME_PATH:
    volume_mounts[MODEL] = modal.Volume.from_name(VOLUME_NAME).with_mount_options(read_only=True, sub_path=VOLUME_PATH)
elif LOCAL_DIR:
    image = image.add_local_dir(LOCAL_DIR, MODEL)


@app.function(image=image, gpu=GPUS, cpu=4.0, memory=16384, timeout=180, max_containers=1,
              block_network=True, restrict_modal_access=True, volumes=volume_mounts)
def run_probe(frame: bytes | None, box: list[float] | None, repeat: int) -> dict:
    scratch = Path("/scratch/sam3-probe")
    scratch.mkdir(exist_ok=True, parents=True)
    scratch.chmod(0o777)
    command = [sys.executable, "-I", f"{PROBE}/probe.py", "--candidate", f"{PROBE}/sam3_washer.py",
               "--weights", MODEL, "--repeat", str(repeat)]
    if frame is not None:
        frame_path = scratch / "frame"
        frame_path.write_bytes(frame)
        frame_path.chmod(0o644)
        command.extend(["--frame", str(frame_path), "--box", *map(str, box)])
    run_as = {"user": 10001, "group": 10001, "extra_groups": []} if os.getuid() == 0 else {}
    env = {**os.environ, "HOME": str(scratch), "HF_HOME": str(scratch / "hf"), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "XDG_CACHE_HOME": str(scratch), "RC_WEIGHTS_DIR": "/weights"}
    proc = subprocess.run(command, capture_output=True, text=True, cwd=scratch, env=env, timeout=150, **run_as)
    if proc.returncode:
        raise RuntimeError(f"Offline SAM 3 probe exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.splitlines()[-1])


@app.local_entrypoint()
def main(frame: str = "", box: str = "", repeat: int = 8, out: str = ""):
    if bool(LOCAL_DIR) == bool(VOLUME_NAME and VOLUME_PATH):
        raise SystemExit("Configure exactly one SAM 3 weight source before running the probe")
    parsed = [float(x) for x in box.split(",")] if box else None
    if (bool(frame) != bool(parsed)) or (parsed and len(parsed) != 4) or not 1 <= repeat <= 32:
        raise SystemExit("Provide --frame with --box x0,y0,x1,y1 and choose 1–32 warm runs")
    result = run_probe.remote(Path(frame).read_bytes() if frame else None, parsed, repeat)
    report = json.dumps(result, indent=2) + "\n"
    if out:
        Path(out).write_text(report)
    print(report, end="")
