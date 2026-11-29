"""Check offline SAM 3 load and time the candidate's box-prompt inference."""

import argparse
import importlib.util
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path


def probe(weights: Path, candidate: Path, image_path: Path | None, box: list[float] | None,
          repeat: int, device: str) -> dict:
    if not weights.is_dir():
        raise FileNotFoundError(weights)
    t0 = time.perf_counter()
    import numpy as np
    import torch
    import transformers
    from PIL import Image, ImageDraw
    from transformers import Sam3Model, Sam3Processor

    spec = importlib.util.spec_from_file_location("sam3_washer", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    imports_ms = 1000 * (time.perf_counter() - t0)
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this probe container")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process")

    t0 = time.perf_counter()
    processor = Sam3Processor.from_pretrained(str(weights), local_files_only=True)
    model, loading_info = Sam3Model.from_pretrained(str(weights), dtype=dtype, local_files_only=True,
                                                   output_loading_info=True)
    anomalies = {k: v for k, v in loading_info.items() if v}
    if anomalies:
        raise RuntimeError(f"Model load reported missing or mismatched weights: {anomalies}")
    model = model.to(device).eval()
    segment = module.WasherSegmenter(model, processor, device, dtype)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    sync()
    load_ms = 1000 * (time.perf_counter() - t0)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if image_path:
        with Image.open(image_path) as raw:
            image = np.asarray(raw.convert("RGB"))
    else:
        tile = Image.new("RGB", (96, 96), (38, 41, 51))
        img = ImageDraw.Draw(tile)
        img.ellipse((20, 25, 75, 70), fill=(190, 185, 180))
        img.ellipse((34, 36, 61, 59), fill=(38, 41, 51))
        image = np.asarray(tile)
        box = [20, 25, 76, 71]

    elapsed, counts = [], []
    for _ in range(repeat + 1):
        t0 = time.perf_counter()
        results = segment(image, box)
        sync()
        elapsed.append(round(1000 * (time.perf_counter() - t0), 2))
        counts.append(len(results))
    return {
        "uid": os.getuid(), "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name() if device == "cuda" else device,
        "dtype": str(dtype), "parameters": model.num_parameters(),
        "weights_bytes": sum(p.stat().st_size for p in weights.iterdir() if p.is_file()),
        "rss_peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                              (1024 ** 2 if sys.platform == "darwin" else 1024), 1),
        "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1) if device == "cuda" else None,
        "imports_ms": round(imports_ms, 2), "offline_load_ms": round(load_ms, 2), "cold_inference_ms": elapsed[0],
        "warm_median_ms": statistics.median(elapsed[1:]), "warm_samples_ms": elapsed[1:],
        "frame": str(image_path) if image_path else "synthetic washer crop", "mask_counts": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("/weights/sam3"))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--box", type=float, nargs=4)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    args = parser.parse_args()
    if (args.frame is None) != (args.box is None) or not 1 <= args.repeat <= 32:
        parser.error("Provide --frame with --box and choose 1–32 warm runs")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    print(json.dumps(probe(args.weights, args.candidate, args.frame, args.box, args.repeat, args.device)))
