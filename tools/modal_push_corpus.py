"""Push teacher-corpus tars from a Modal volume to a PRIVATE Hugging Face dataset, entirely inside Modal (nothing
passes through a laptop).

    modal secret create hf-push HF_TOKEN=<write token>      # once, by whoever owns the HF target (never on the board)
    modal run tools/modal_push_corpus.py --repo <org-or-user>/fastener-teacher-corpus \
        --paths teacher/fastener_corpus_v1,teacher/fastener_corpus_v1_a4979fc

Each volume path is uploaded under the same path in the dataset, with a README noting the engine pack. The repo is
created private if missing. Uses huggingface_hub.upload_large_folder (resumable, chunked). Env: RC_CORPUS_VOLUME
(default ghost-store), RC_HF_SECRET (default hf-push).
"""
from __future__ import annotations

import os

import modal

VOLUME = os.environ.get("RC_CORPUS_VOLUME", "ghost-store")
SECRET = os.environ.get("RC_HF_SECRET", "hf-push")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=0.30")
app = modal.App("rc-push-corpus", image=image)
vol = modal.Volume.from_name(VOLUME)

NOTES = {
    "teacher/fastener_corpus_v1": "Engine pack f864e36 (BEFORE the a4979fc safety box). Teacher on truth, recipe "
                                  "configs/fastener_corpus_v1.json, partial tranche. Some motions would protective-stop "
                                  "on a4979fc (flange speed > 0.6 m/s, box planes): filter or relabel before training.",
    "teacher/fastener_corpus_v1_a4979fc": "Engine pack a4979fc (safety box). 8-episode smoke; protective-stopped "
                                          "episodes were not written.",
}


@app.function(volumes={"/vol": vol}, secrets=[modal.Secret.from_name(SECRET)], cpu=4.0, memory=8192,
              timeout=4 * 3600)
def push(repo: str, paths: list[str]) -> dict:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    stage = "/tmp/stage"
    os.makedirs(stage, exist_ok=True)
    summary = {}
    lines = ["# Fastener teacher corpus (tars from rc/oracle/fastener_record)", ""]
    for p in paths:
        src = f"/vol/{p}"
        n = sum(1 for _r, _d, fs in os.walk(src) for f in fs if f.endswith(".tar"))
        gb = sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(src) for f in fs if f.endswith(".tar")) / 1e9
        summary[p] = {"tars": n, "gb": round(gb, 2)}
        lines.append(f"- `{p}`: {n} tars, {gb:.1f} GB. {NOTES.get(p, '')}")
        dst = os.path.join(stage, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            os.symlink(src, dst)           # upload_large_folder follows the link; no copy
    with open(os.path.join(stage, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=stage, allow_patterns=["*.tar", "README.md"])
    return summary


@app.local_entrypoint()
def main(repo: str, paths: str = "teacher/fastener_corpus_v1,teacher/fastener_corpus_v1_a4979fc"):
    print(push.remote(repo, [p for p in paths.split(",") if p]))
    print(f"done: https://huggingface.co/datasets/{repo} (private)")
