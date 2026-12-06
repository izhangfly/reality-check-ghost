"""RSI round driver: rollout corrections -> merge into corpus -> emit retrain spec.

    python tools/pi05/rsi_round.py --round 1 \
        --checkpoint /store/pi05_r1/checkpoints/000500 \
        --corpus ~/data/pi05_corpus_v2 --pack configs/probes \
        --tasks probe_m30_to_hole,probe_bolt_through_washer --seeds 0-11

Steps: (1) correction_recorder rolls the checkpoint out, teacher takes over on
failure, frames labelled ":correction"; (2) corrections merged into a fresh
corpus copy; (3) prints the swarm spec with init_from pointing at the input
checkpoint. Each round reuses the same corpus root name with a round suffix so
provenance stays obvious.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--corpus", required=True, help="merged corpus root from the previous round")
    ap.add_argument("--pack", default=str(ROOT / "configs" / "probes"))
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0-11")
    ap.add_argument("--workdir", default=str(Path.home() / "data"))
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    wd = Path(args.workdir)
    corr = wd / f"pi05_corrections_r{args.round}"
    merged = wd / f"pi05_corpus_r{args.round}"

    rec = ROOT / "tools" / "pi05" / "correction_recorder.py"
    run([args.python, str(rec), "--pack", args.pack, "--tasks", args.tasks,
         "--seeds", args.seeds, "--policy", args.checkpoint,
         "--stats-root", args.corpus, "--out", str(corr)])

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    n_corr = LeRobotDataset(repo_id="corr", root=str(corr)).meta.total_episodes
    print(f"corrections recorded: {n_corr}", flush=True)

    merger = ROOT / "tools" / "pi05" / "merge_shards.py"
    run([args.python, str(merger), "--in", args.corpus, str(corr), "--out", str(merged)])

    spec = {
        "name": f"pi05_r{args.round}",
        "dataset_volume_path": f"lerobot/{merged.name}",
        "gpus": 16, "gpu_type": "H200",
        "steps": 3000, "batch_per_gpu": 32, "save_freq": 500,
        "init_from": args.checkpoint,
    }
    print("RETRAIN SPEC:\n" + json.dumps(spec, indent=2), flush=True)


if __name__ == "__main__":
    main()
