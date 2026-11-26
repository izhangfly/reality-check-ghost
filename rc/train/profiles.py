"""Training profiles: what each machine can realistically run.

The M2 Pro (16 GB unified memory) is for rehearsal and small students: ACT, short SmolVLA smoke runs,
the phase head and the residual head. Anything at pi0.5 scale (3.6B) needs a cloud GPU.
Numbers marked "measured" come from rc/train/bench_mac.py on this laptop; others are estimates.
"""
from __future__ import annotations

PROFILES: dict[str, dict] = {
    # --- laptop (Apple M2 Pro, MPS) ----------------------------------------------------------------
    "mac-smoke": {"backbone": "act", "steps": 200, "batch_size": 8, "chunk_size": 30, "num_workers": 2,
                  "why": "pipeline check: dataset loads, loss falls, checkpoint loads in the judged policy"},
    "mac-act": {"backbone": "act", "steps": 4000, "batch_size": 8, "chunk_size": 30, "num_workers": 2,
                "why": "flywheel student on the laptop; ~1 h at ~1.2 step/s (measured on M2 Pro for ACT, Sep 2026)"},
    "mac-smolvla-smoke": {"backbone": "smolvla", "steps": 30, "batch_size": 2, "chunk_size": 30,
                          "num_workers": 0, "why": "proves SmolVLA fine-tuning + loading works end to end; not a usable policy"},
    # --- cloud (Modal H100 80 GB) -------------------------------------------------------------------
    "cloud-smolvla": {"backbone": "smolvla", "steps": 8000, "batch_size": 32, "chunk_size": 30,
                      "num_workers": 8, "why": "flywheel student / possible final; ~1 h on H100 (estimate)"},
    "cloud-pi05": {"backbone": "pi05", "steps": 6000, "batch_size": 16, "chunk_size": 30,
                   "num_workers": 8, "why": "final model; ~3 h on H100 in bf16 (estimate); 2 runs max"},
    "cloud-pi05-lora": {"backbone": "pi05", "steps": 6000, "batch_size": 16, "chunk_size": 30,
                        "num_workers": 8, "use_peft": True, "why": "if full fine-tuning OOMs or runs long"},
}


def get(name: str) -> dict:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    return {k: v for k, v in PROFILES[name].items() if k != "why"}
