"""Compare the exact packaged washer correction with the incumbent and an edge-only fit.

Pass the output of gen_sam3_washer_frames.py. All measurements are computed before
looking at the physical target coordinates. The input folder contains policy-visible
captures, and its sibling truth folder is read only for scoring.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "teacher"))
from ghost.perception.sam3_washer import load_washer_segmenter, refine_washer_xy
from ghost.perception.vlm_local.classical.vision import Camera


def edge_masks(crop, _box):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    masks = []
    for contour in contours:
        if len(contour) >= 5:
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
            masks.append((mask.astype(bool), 1.0))
    return masks


def measure(info, rgb, segmenter):
    cam = dict(info["camera"])
    for field in ("pos", "mat"):
        cam[field] = np.asarray(cam[field], dtype=float)
    camera = Camera(**cam)
    baseline = np.asarray(info["baseline_position_world"][:2])
    if not info.get("sam3_hook_called"):
        return baseline, baseline, {"reason": "ineligible"}, baseline, {"reason": "ineligible"}
    detector = info["sam3_detector_xy"]
    args = (rgb, info["detector"]["bbox_xyxy"], camera, info["top_z"], detector)
    sam, diagnostics = refine_washer_xy(*args, segmenter)
    edge, edge_diagnostics = refine_washer_xy(*args, edge_masks)
    # The runtime overrides the incumbent only when the candidate explicitly accepts.
    return (baseline, sam if diagnostics["reason"] == "accepted" else baseline, diagnostics,
            edge if edge_diagnostics["reason"] == "accepted" else baseline, edge_diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    segmenter = load_washer_segmenter(args.weights, args.device)
    print(f"SAM 3 loaded from {args.weights} on {segmenter.device} in {time.perf_counter()-start:.2f} s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for manifest in sorted((args.frames / "cases").glob("*.json")):
            case = json.loads(manifest.read_text())
            key = case["case_id"]
            info_path = args.frames / "inputs" / key / "first/input.json"
            row = {"case": key, "split": case["split"], "capture_status": case.get("status")}
            if not info_path.is_file():
                row["error"] = case.get("error", "missing first input")
            else:
                data = json.loads(info_path.read_text())
                with Image.open(info_path.parent / data["image"]) as image:
                    rgb = np.asarray(image.convert("RGB"))
                base, sam, meta, edge, edge_meta = measure(data, rgb, segmenter)
                truth = json.loads((args.frames / "truth" / key / "first/truth.json").read_text())
                target = np.asarray(truth["target_position_world"][:2])
                def error_mm(xy):
                    return round(float(1000*np.linalg.norm(xy-target)), 4)
                row.update(kit=data["target_kit"], selected_physical=truth["baseline_nearest_washer"],
                           intended_physical=truth["target"], baseline_mm=error_mm(base), sam_mm=error_mm(sam),
                           edge_mm=error_mm(edge), sam=meta, edge=edge_meta)
            print(json.dumps(row), file=out, flush=True)
            print(key, row.get("baseline_mm"), row.get("sam_mm"), row.get("sam",{}).get("reason"), row.get("error"),flush=True)


if __name__ == "__main__":
    main()
