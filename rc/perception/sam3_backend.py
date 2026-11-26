"""SAM 3 backend: promptable concept segmentation with text prompts (transformers 5.22 Sam3Model).

One vision pass per call over all images (batched: overhead/left/right + goal), then one DETR+mask
decoder pass per text prompt reusing the cached vision features. Text embeddings are cached per prompt.
The model is loaded once per process (module-level cache) so several GhostPerception objects share it.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np

from rc.common.types import Privileged

from .masks import Instance

_MODELS: dict[tuple, tuple] = {}


def _pick_device(pref: str):
    import torch
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pick_dtype(pref: str, device: str):
    import torch
    if pref and pref != "auto":
        return getattr(torch, pref)
    return torch.float16 if device in ("mps", "cuda") else torch.float32


def load_sam3(model_id: str, device: str = "auto", dtype: str = "auto", local_files_only: bool = True):
    """Returns (model, processor, device, torch_dtype). Cached per (id, device, dtype)."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    dev = _pick_device(device)
    dt = _pick_dtype(dtype, dev)
    key = (model_id, dev, str(dt))
    if key not in _MODELS:
        kw = {"local_files_only": local_files_only} if not os.path.isdir(model_id) else {}
        proc = Sam3Processor.from_pretrained(model_id, **kw)
        model = Sam3Model.from_pretrained(model_id, dtype=dt, **kw).to(dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _MODELS[key] = (model, proc, dev, dt)
    return _MODELS[key]


def resolve_model(cfg: dict) -> str:
    """sam3_model if it is a directory; else <weights_dir>/sam3 (judged container: /weights/sam3); else the
    HF id (loaded from the local HF cache)."""
    mid = cfg.get("sam3_model", "ml-resources/sam3")
    if os.path.isdir(mid):
        return mid
    wd = cfg.get("weights_dir")
    if wd and os.path.isfile(os.path.join(wd, "sam3", "config.json")):
        return os.path.join(wd, "sam3")
    return mid


def export_sam3(out_dir: str, model_id: str = "ml-resources/sam3", dtype: str = "float16") -> str:
    """Save the detector-only Sam3Model (+ processor) for /weights/sam3 (fp16 is about half the size of
    the HF snapshot, which also carries the video tracker)."""
    import torch
    from transformers import Sam3Model, Sam3Processor
    kw = {} if os.path.isdir(model_id) else {"local_files_only": True}
    proc = Sam3Processor.from_pretrained(model_id, **kw)
    model = Sam3Model.from_pretrained(model_id, dtype=getattr(torch, dtype), **kw)
    model.save_pretrained(out_dir)
    proc.save_pretrained(out_dir)
    return out_dir


class Sam3Backend:
    name = "sam3"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model, self.proc, self.device, self.dtype = load_sam3(
            resolve_model(cfg), cfg.get("sam3_device", "auto"),
            cfg.get("sam3_dtype", "auto"), cfg.get("sam3_local_files_only", True))
        self._text_cache: dict[str, tuple] = {}
        self.last_timing: dict[str, float] = {}

    def _text(self, prompt: str):
        import torch
        if prompt not in self._text_cache:
            ti = self.proc(text=[prompt], return_tensors="pt")
            ids = ti["input_ids"].to(self.device)
            am = ti["attention_mask"].to(self.device)
            with torch.inference_mode():
                feats = self.model.get_text_features(input_ids=ids, attention_mask=am).pooler_output
            self._text_cache[prompt] = (feats, am)
        return self._text_cache[prompt]

    def segment(self, images: dict[str, np.ndarray], prompts: list[str],
                privileged: Privileged | None = None) -> dict[str, dict[str, list[Instance]]]:
        import torch
        keys = list(images)
        if not keys:
            return {}
        thr = float(self.cfg.get("sam3_threshold", 0.3))
        mthr = float(self.cfg.get("sam3_mask_threshold", 0.5))
        sizes = [tuple(images[k].shape[:2]) for k in keys]
        t0 = time.perf_counter()
        with torch.inference_mode():
            vi = self.proc(images=[images[k] for k in keys], return_tensors="pt")
            pv = vi["pixel_values"].to(self.device, self.dtype)
            vis = self.model.get_vision_features(pixel_values=pv)
            t1 = time.perf_counter()
            out = {k: {} for k in keys}
            B = len(keys)
            for p in prompts:
                feats, am = self._text(p)
                te = SimpleNamespace(pooler_output=feats.expand(B, -1, -1))
                o = self.model(vision_embeds=vis, text_embeds=te, attention_mask=am.expand(B, -1))
                res = self.proc.post_process_instance_segmentation(o, threshold=thr, mask_threshold=mthr,
                                                                   target_sizes=sizes)
                for k, r in zip(keys, res):
                    sc = r["scores"].float().cpu().numpy()
                    ms = r["masks"].bool().cpu().numpy() if len(sc) else np.zeros((0, *images[k].shape[:2]), bool)
                    insts = [Instance(m, float(s), {p}) for m, s in zip(ms, sc) if m.any()]
                    insts.sort(key=lambda i: -i.score)
                    out[k][p] = insts
            if self.device == "mps":
                torch.mps.synchronize()
        t2 = time.perf_counter()
        self.last_timing = {"vision_s": t1 - t0, "prompts_s": t2 - t1, "n_images": B, "n_prompts": len(prompts)}
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="export SAM 3 (detector only) for /weights/sam3")
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="ml-resources/sam3")
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()
    print(export_sam3(a.out_dir, a.model, a.dtype))
