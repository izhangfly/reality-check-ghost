"""Job templates offered by the Jobs page. A worker receives `spec` as JSON (RC_JOB_SPEC_FILE) and decides
what to run with its own --cmd-template, so these are suggestions, not a contract."""
JOB_TEMPLATES: dict[str, dict] = {
    "train-smolvla": {
        "kind": "train",
        "label": "Train SmolVLA (student round)",
        "spec": {"backbone": "smolvla", "dataset_ids": [], "steps": 20000, "batch_size": 64,
                 "lr": 1e-4, "view_mode": "painted-sam3", "gpu": "H100", "push_to": "hf://<user>/<repo>"},
    },
    "train-pi05": {
        "kind": "train",
        "label": "Train pi0.5 (big run, ask before spending)",
        "spec": {"backbone": "pi05", "mode": "lora", "dataset_ids": [], "steps": 30000, "batch_size": 32,
                 "view_mode": "painted-sam3", "gpu": "H100", "push_to": "hf://<user>/<repo>"},
    },
    "train-act": {
        "kind": "train",
        "label": "Train ACT baseline",
        "spec": {"backbone": "act", "dataset_ids": [], "steps": 20000, "chunk": 30, "gpu": "A10G"},
    },
    "eval-clean": {
        "kind": "eval",
        "label": "Eval checkpoint, clean sim",
        "spec": {"checkpoint": "hf://<user>/<repo>", "suite": "clean", "tasks": "all", "seeds": "0-19"},
    },
    "eval-perturbed": {
        "kind": "eval",
        "label": "Eval checkpoint, perturbation battery",
        "spec": {"checkpoint": "hf://<user>/<repo>", "suite": "perturbed", "tasks": "all", "seeds": "0-9",
                 "axes": ["cam_extrinsics", "intrinsics", "white_balance", "jpeg", "latency", "gripper_speed",
                          "friction", "table_height", "sam3_grounding", "distractors"]},
    },
    "factory": {
        "kind": "factory",
        "label": "Data factory: oracle demos",
        "spec": {"tasks": "all", "episodes": 200, "dr": "default", "dart_noise": 0.02, "view_mode": "painted-sam3"},
    },
    "forecast": {
        "kind": "forecast",
        "label": "Reality-gap forecast for checkpoints",
        "spec": {"checkpoints": ["hf://<user>/<repo>"], "battery": "default"},
    },
}
