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
                  action_source: str = "auto", tasks: str = "", vcodec: str = "h264") -> dict:
    src_p = Path(src if src.startswith("/store/") else f"/store/{src}")
    dst = Path(out if out.startswith("/store/") else f"/store/{out}")
    if dst.exists():
        raise FileExistsError(f"{dst} exists; pick a new --out")
    tmp = Path("/tmp/import") / dst.name
    cmd = [sys.executable, "-m", "rc.data.import_episodes", "--src", str(src_p), "--out", str(tmp),
           "--workers", str(workers), "--height", str(height), "--width", str(width),
           "--action-source", action_source, "--vcodec", vcodec]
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
                  limit: int = 0, workers: int = 28, tasks: str = "", action_source: str = "auto",
                  height: int = 288, width: int = 512):
    print(json.dumps(import_remote.remote(src, out, limit=limit, workers=workers, tasks=tasks,
                                          action_source=action_source, height=height, width=width), indent=2))


# SAM 3 from an ungated mirror of facebook/sam3 (SAM License: redistribution allowed with the licence, which is kept
# next to the weights). Pinned revision and the hash of the copy already used in rehearsal on Ian's Mac.
SAM3_REPO, SAM3_REV = "ml-resources/sam3", "20961f4c7373c6095fea4aa157dee2fe98e108cf"
SAM3_SHA256 = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"


@app.function(volumes={"/store": store}, timeout=3600, cpu=4, memory=8192)
def fetch_sam3(out: str = "/store/weights/sam3") -> dict:
    import hashlib

    from huggingface_hub import snapshot_download

    snapshot_download(SAM3_REPO, revision=SAM3_REV, local_dir=out, token=False,
                      allow_patterns=["*.json", "*.txt", "LICENSE", "README.md", "model.safetensors"])
    h = hashlib.sha256()
    with open(f"{out}/model.safetensors", "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != SAM3_SHA256:
        raise RuntimeError(f"SAM 3 weights hash {h.hexdigest()} differs from the pinned copy")
    store.commit()
    return {"out": out, "sha256": h.hexdigest(), "files": sorted(p.name for p in Path(out).iterdir() if p.is_file())}


@app.local_entrypoint()
def sam3():
    print(json.dumps(fetch_sam3.remote(), indent=2))


# Sharded import: one container per slice of the archives (the importer encodes one episode stream at a time, so a full
# corpus in one process takes hours), then LeRobot's own aggregation concatenates the shard videos without re-encoding.
@app.function(volumes={"/store": store}, timeout=3 * 3600, cpu=8, memory=16384, max_containers=48, retries=1)
def import_shard(job: dict) -> dict:
    store.reload()
    dst = Path("/store/lerobot") / f"{job['out']}_shards" / f"s{job['k']:03d}"
    if (dst / "import_summary.json").is_file():
        return json.loads((dst / "import_summary.json").read_text()) | {"k": job["k"]}
    work, tmp = Path("/tmp/shard_src"), Path("/tmp/import") / f"s{job['k']:03d}"
    for d in (work, tmp):
        shutil.rmtree(d, ignore_errors=True)
    for rel in job["tars"]:
        link = work / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        local = Path("/store") / job["src"] / rel
        shutil.copyfile(local, link)
    subprocess.run([sys.executable, "-m", "rc.data.import_episodes", "--src", str(work), "--out", str(tmp), "--workers", "6",
                    "--height", str(job["height"]), "--width", str(job["width"]), "--vcodec", "h264"], check=True, cwd="/repo")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(tmp, dst)
    store.commit()
    return json.loads((dst / "import_summary.json").read_text()) | {"k": job["k"]}


@app.function(volumes={"/store": store}, timeout=3 * 3600, cpu=16, memory=65536)
def merge_shards(out: str, ks: list[int]) -> dict:
    from lerobot.datasets.aggregate import aggregate_datasets

    store.reload()
    dst = Path("/store/lerobot") / out
    if dst.exists():
        raise FileExistsError(f"{dst} exists; pick a new --out")
    roots = []
    for k in ks:
        local = Path("/tmp/shards") / f"s{k:03d}"
        shutil.copytree(Path("/store/lerobot") / f"{out}_shards" / f"s{k:03d}", local)
        roots.append(local)
    merged = Path("/tmp/merged") / out
    aggregate_datasets([f"local/{r.name}" for r in roots], f"local/{out}", roots=roots, aggr_root=merged)
    episodes, frames, per_task = 0, 0, {}
    with (merged / "episodes_meta.jsonl").open("w") as f:
        for r in roots:
            for line in (r / "episodes_meta.jsonl").read_text().splitlines():
                row = json.loads(line)
                row["episode_index"] += episodes
                f.write(json.dumps(row) + "\n")
            s = json.loads((r / "import_summary.json").read_text())
            episodes += s["episodes"]
            frames += s["frames"]
            for t, n in s["per_task"].items():
                per_task[t] = per_task.get(t, 0) + n
    info = json.loads((merged / "meta" / "info.json").read_text())
    if (info["total_episodes"], info["total_frames"]) != (episodes, frames):
        raise RuntimeError(f"merge mismatch: info {info['total_episodes']}/{info['total_frames']} vs shards {episodes}/{frames}")
    summary = {"episodes": episodes, "frames": frames, "per_task": per_task, "shards": len(roots), "volume_path": str(dst)}
    (merged / "import_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.copytree(merged, dst)
    store.commit()
    return summary


@app.local_entrypoint()
def import_sharded(src: str = "teacher/fastener_corpus_v2_sub8/episodes", out: str = "fastener_v2_raw", shards: int = 40,
                   height: int = 288, width: int = 512):
    rels = sorted((e.path.split(src.strip("/") + "/", 1)[1] for e in store.listdir(src, recursive=True)
                   if e.path.endswith(".tar")), key=lambda r: (int(Path(r).stem) % 997, r))
    if not rels:
        raise SystemExit(f"no episode archives under {src}")
    shards = max(1, min(shards, len(rels)))
    jobs = [{"k": k, "src": src, "out": out, "tars": rels[k::shards], "height": height, "width": width} for k in range(shards)]
    print(f"[import] {len(rels)} archives in {shards} shards -> /store/lerobot/{out}", flush=True)
    done = []
    for r in import_shard.map(jobs, order_outputs=False):
        done.append(r)
        print(f"[import] shard {r['k']}: {r['episodes']} episodes, {r['frames']} frames, {r['skipped']} skipped "
              f"({len(done)}/{shards})", flush=True)
    print(json.dumps(merge_shards.remote(out, sorted(r["k"] for r in done)), indent=2))
