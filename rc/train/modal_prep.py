"""Modal prep for VLA training: the PaliGemma tokenizer and the teacher-corpus import, both onto ghost-store.

    modal run rc/train/modal_prep.py::tokenizer
        Builds a transformers tokenizer for pi0.5 at /store/hf/paligemma-tokenizer from Google's own public copy of
        the PaliGemma SentencePiece model (gs://big_vision/paligemma_tokenizer.model, the file openpi downloads
        anonymously). It is the same vocabulary pi05_base was trained with; the HF repo google/paligemma-3b-pt-224
        is gated, so training and the judged container both read this folder instead (tools/build_pi05_weights.py
        ships it in /weights/tokenizer with the Gemma Terms of Use and NOTICE).

    modal run rc/train/modal_prep.py::import_corpus --src teacher/fastener_corpus_v1_a4979fc/episodes \
        --out lerobot/fastener_corpus_v1 [--limit 2]
        Runs rc.data.import_episodes in a 32-CPU container: tars on the volume -> LeRobot v3 dataset on the volume.
        Builds in /tmp (fast local disk) and copies the finished dataset to /store in one pass.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/repo")   # /root/<file>.py inside the container
SPM_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .uv_pip_install("lerobot[smolvla,pi,peft,training]==0.7.0", "transformers==5.22.2", "httpx", "pyyaml", "huggingface_hub",
                    "sentencepiece", "protobuf")
    .env({"PYTHONPATH": "/repo"})
    .add_local_dir(str(ROOT / "rc"), "/repo/rc")
)
app = modal.App("ghost-prep", image=image)
store = modal.Volume.from_name("ghost-store", create_if_missing=True)


@app.function(volumes={"/store": store}, timeout=1800, cpu=4)
def build_tokenizer(out: str = "/store/hf/paligemma-tokenizer") -> dict:
    import urllib.request

    import sentencepiece as spm
    from transformers import AutoTokenizer

    work = Path("/tmp/tok")
    work.mkdir(parents=True, exist_ok=True)
    model = work / "tokenizer.model"
    urllib.request.urlretrieve(SPM_URL, model)
    # transformers 5: build from the SentencePiece file by letting AutoTokenizer convert it (needs sentencepiece +
    # protobuf); a bare GemmaTokenizerFast(vocab_file=...) yields an empty 5-token vocab.
    (work / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "GemmaTokenizer", "add_bos_token": True, "add_eos_token": False,
        "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>",
        "padding_side": "right", "model_max_length": 1000000000000000019884624838656}))
    tok = AutoTokenizer.from_pretrained(str(work))
    if len(tok) < 250000:
        from transformers.convert_slow_tokenizer import GemmaConverter
        from transformers import PreTrainedTokenizerFast
        import types
        conv = GemmaConverter(types.SimpleNamespace(vocab_file=str(model), add_bos_token=True, add_eos_token=False))
        tok = PreTrainedTokenizerFast(tokenizer_object=conv.converted(), bos_token="<bos>", eos_token="<eos>",
                                      pad_token="<pad>", unk_token="<unk>", padding_side="right")
    dst = Path(out)
    if dst.exists():
        shutil.rmtree(dst)
    tok.save_pretrained(str(dst))
    shutil.copy2(model, dst / "tokenizer.model")
    (dst / "SOURCE.txt").write_text(f"SentencePiece model from {SPM_URL} (Google big_vision, public).\n"
                                    "Gemma is provided under and subject to the Gemma Terms of Use found at "
                                    "gemma.ai/resources/terms\n")
    # Check: reload through AutoTokenizer (what lerobot's TokenizerProcessorStep does) and compare ids with the raw
    # SentencePiece model on pi0.5-style prompts.
    sp = spm.SentencePieceProcessor(model_file=str(model))
    re_tok = AutoTokenizer.from_pretrained(str(dst))
    prompts = ["Task: put the m24 nut in its pocket, State: 128 130 127 99 140 133;\nAction: ",
               "Task: place the bolt head-up in the 28 mm hole and the nut flat in its pocket, State: 1 2 3;\nAction: ",
               "Task: <loc0123> stack the washer on the bolt, State: ;\nAction: "]
    checks = []
    for p in prompts:
        a = re_tok(p, add_special_tokens=True)["input_ids"]
        b = [sp.bos_id()] + sp.encode(p)
        checks.append({"prompt": p[:40], "hf_len": len(a), "spm_len": len(b), "equal": a == b})
    store.commit()
    return {"out": str(dst), "vocab": len(re_tok), "spm_vocab": sp.get_piece_size(), "class": type(re_tok).__name__,
            "pad_id": re_tok.pad_token_id, "bos_id": re_tok.bos_token_id, "files": sorted(p.name for p in dst.iterdir()),
            "checks": checks}


@app.function(volumes={"/store": store}, timeout=6 * 3600, cpu=32, memory=65536)
def import_remote(src: str, out: str, limit: int = 0, workers: int = 28, height: int = 144, width: int = 256,
                  action_source: str = "auto", tasks: str = "") -> dict:
    src_p = Path(src if src.startswith("/store/") else f"/store/{src}")
    dst = Path(out if out.startswith("/store/") else f"/store/{out}")
    if dst.exists():
        raise FileExistsError(f"{dst} exists; pick a new --out")
    tmp = Path("/tmp/import") / dst.name
    cmd = [sys.executable, "-m", "rc.data.import_episodes", "--src", str(src_p), "--out", str(tmp),
           "--workers", str(workers), "--height", str(height), "--width", str(width),
           "--action-source", action_source, "--vcodec", "libsvtav1"]
    if limit:
        cmd += ["--limit", str(limit)]
    if tasks:
        cmd += ["--tasks", tasks]
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd="/repo")
    t_import = time.time() - t0
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(tmp, dst)
    store.commit()
    summary = json.loads((dst / "import_summary.json").read_text())
    summary.update({"import_s": round(t_import), "copy_s": round(time.time() - t0 - t_import), "volume_path": str(dst)})
    return summary


@app.local_entrypoint()
def tokenizer(out: str = "/store/hf/paligemma-tokenizer"):
    print(json.dumps(build_tokenizer.remote(out), indent=2))


@app.local_entrypoint()
def import_corpus(src: str = "teacher/fastener_corpus_v1_a4979fc/episodes", out: str = "lerobot/fastener_corpus_v1",
                  limit: int = 0, workers: int = 28, tasks: str = "", action_source: str = "auto"):
    print(json.dumps(import_remote.remote(src, out, limit=limit, workers=workers, tasks=tasks,
                                          action_source=action_source), indent=2))


@app.local_entrypoint()
def import_shards(src: str = "teacher/fastener_corpus_v1_a4979fc/episodes",
                  out: str = "lerobot/fastener_corpus_v1_a4979fc_shards", workers: int = 16, action_source: str = "auto"):
    """One import container per task folder -> <out>/<task> (LeRobot v3 each); merge with tools/pi05's shard merger."""
    import subprocess as sp
    import shutil
    cli = shutil.which("modal") or str(Path(sys.executable).parent / "modal")
    listing = sp.run([cli, "volume", "ls", "ghost-store", src], capture_output=True, text=True).stdout.split()
    tasks = sorted({Path(p).name for p in listing if p.strip()})
    print(f"[import-shards] {len(tasks)} tasks: {tasks}")
    args = [(src, f"{out}/{t}", 0, workers, 144, 256, action_source, t) for t in tasks]
    for res in import_remote.starmap(args, return_exceptions=True, order_outputs=False):
        if isinstance(res, Exception):
            print(f"[import-shards] error: {res!r}", flush=True)
        else:
            print(json.dumps({k: res.get(k) for k in ("volume_path", "episodes", "frames", "skipped", "import_s")}), flush=True)


@app.function(volumes={"/store": store}, timeout=4 * 3600, cpu=16, memory=65536)
def merge_remote(shards: str, out: str) -> dict:
    """LeRobot aggregate_datasets over every shard folder under `shards` -> one dataset at `out` (both on the volume)."""
    from lerobot.datasets.aggregate import aggregate_datasets
    src = Path(shards if shards.startswith("/store/") else f"/store/{shards}")
    dst = Path(out if out.startswith("/store/") else f"/store/{out}")
    if dst.exists():
        raise FileExistsError(f"{dst} exists")
    roots = sorted(p for p in src.iterdir() if (p / "meta" / "info.json").is_file())
    tmp = Path("/tmp/merged") / dst.name
    t0 = time.time()
    aggregate_datasets(repo_ids=[f"local/{p.name}" for p in roots], aggr_repo_id=f"local/{dst.name}", roots=roots,
                       aggr_root=tmp)
    info = json.loads((tmp / "meta" / "info.json").read_text())
    shutil.copytree(tmp, dst)
    store.commit()
    return {"out": str(dst), "shards": len(roots), "episodes": info.get("total_episodes"),
            "frames": info.get("total_frames"), "merge_s": round(time.time() - t0)}


@app.local_entrypoint()
def merge(shards: str = "lerobot/fastener_corpus_v1_a4979fc_shards", out: str = "lerobot/fastener_corpus_v1_a4979fc"):
    print(json.dumps(merge_remote.remote(shards, out), indent=2))
