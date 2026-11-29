"""Washer-on-bolt ACT on Modal, end to end in one container: teacher demos -> train -> in-engine eval.

No dataset transfer: the demos are regenerated in the container from the teacher (state only, about a minute on
32 cores), so the launcher needs only this repo and a Modal token. The engine is the live contestant pack,
downloaded when the image is built. Outputs go to the ghost-store volume under act_wob/<name>/.

    modal run tools/act_wob_modal.py --name v1 --seeds 0-999 --steps 20000
    modal run tools/act_wob_modal.py --name smoke --seeds 0-15 --steps 300 --eval-seeds 5000-5003   # ~2 min check

Volume layout: act_wob/<name>/{clean.npz,dart.npz}  demos (see tools/act_wob.py), lerobot/ (LeRobot v3, no videos),
act_wob.pt (checkpoint), eval.json (ACT vs teacher on held-out seeds), log.txt.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PACK_URL = "https://w3joe.github.io/reality-check/reality-check-contestant-pack.zip"
IGNORE = [".git", "**/__pycache__", "**/*.pyc", ".venv", "results", "**/.DS_Store", "**/*.mp4", "portal", "docs", "notes"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "unzip", "ffmpeg", "libgl1", "libegl1", "libglib2.0-0", "libgomp1")
    .uv_pip_install("lerobot[dataset]==0.7.0", "mujoco==4.0.1", "numpy>=2.0,<2.3", "pillow",
                    "opencv-python-headless", "scipy", "pyyaml")
    .run_commands(f"curl -sL -o /tmp/pack.zip {PACK_URL} && unzip -q /tmp/pack.zip -d /opt && rm /tmp/pack.zip "
                  "&& test -d /opt/reality-check-practice/engine")
    .env({"RC_ENGINE": "/opt/reality-check-practice/engine", "RC_STORE": "/store", "PYTHONPATH": "/repo",
          "HF_HOME": "/tmp/hf", "HF_LEROBOT_HOME": "/tmp/lerobot", "MUJOCO_GL": "egl"})
    .add_local_dir(str(ROOT), "/repo", ignore=IGNORE)
)

app = modal.App("ghost-act-wob", image=image)
store = modal.Volume.from_name("ghost-store", create_if_missing=True)


@app.function(gpu="H100", cpu=32.0, memory=65536, timeout=3600, volumes={"/store": store})
def pipeline(name: str, seeds: str, steps: int, batch: int, eval_seeds: str, dart: bool, dim: int, enc: int,
             dec: int, chunk: int, execute: int, state_noise: float,
             export: bool = True) -> dict:
    out = Path("/store/act_wob") / name
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.txt").open("a")

    def run(*args: str) -> str:
        cmd = [sys.executable, "/repo/tools/act_wob.py", *args]
        print("$", " ".join(cmd), flush=True)
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        for line in p.stdout:
            lines.append(line)
            log.write(line)
            if not line.startswith("["):
                print(line, end="", flush=True)
        if p.wait() != 0:
            raise RuntimeError(f"{args[0]} failed:\n" + "".join(lines[-30:]))
        return "".join(lines)

    data = [str(out / "clean.npz")]
    gen = {"clean": run("gen", "--seeds", seeds, "--workers", "30", "--out", data[0]).splitlines()[-1]}
    if dart:
        lo, hi = seeds.split("-")
        shifted = f"{int(lo) + 100000}-{int(hi) + 100000}"
        data.append(str(out / "dart.npz"))
        gen["dart"] = run("gen", "--seeds", shifted, "--workers", "30", "--noise", "0.01", "--noise-prob", "0.03",
                          "--out", data[1]).splitlines()[-1]
    store.commit()
    if export:  # slow for >100 episodes; training reads the npz directly
        run("export", "--data", ",".join(data), "--out", str(out / "lerobot"))
    train = run("train", "--data", ",".join(data), "--out", str(out), "--steps", str(steps), "--batch", str(batch),
                "--dim", str(dim), "--enc", str(enc), "--dec", str(dec), "--chunk", str(chunk),
                "--state-noise", str(state_noise), "--save", "2000", "--log", "500")
    store.commit()
    run("eval", "--ckpt", str(out / "act_wob.pt"), "--seeds", eval_seeds, "--workers", "30", "--execute", str(execute),
        "--teacher", "--out", str(out / "eval.json"))
    log.close()
    store.commit()
    return {"volume": "ghost-store", "dir": f"act_wob/{name}", "gen": gen, "train_tail": train.splitlines()[-2:],
            "eval": json.loads((out / "eval.json").read_text())["summary"]}


@app.local_entrypoint()
def main(name: str = "v1", seeds: str = "0-999", steps: int = 20000, batch: int = 1024, eval_seeds: str = "5000-5049",
         dart: bool = True, dim: int = 256, enc: int = 2, dec: int = 1, chunk: int = 16, execute: int = 4,
         state_noise: float = 0.0, export: bool = True):
    print(json.dumps(pipeline.remote(name, seeds, steps, batch, eval_seeds, dart, dim, enc, dec, chunk, execute,
                                     state_noise, export), indent=1))
