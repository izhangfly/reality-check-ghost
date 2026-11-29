#!/usr/bin/env python3
"""Build and check the Kestrel + SAM 3 weights bundle from intact local sources."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, manifest):
    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    expected = set(manifest["files"]) | {"MANIFEST.json"}
    if files != expected:
        raise ValueError(f"unexpected paths {sorted(files - expected)}; missing {sorted(expected - files)}")
    for name, info in manifest["files"].items():
        path = root / name
        if path.stat().st_size != info["bytes"] or sha256(path) != info["sha256"]:
            raise ValueError(f"size or SHA-256 mismatch: {name}")


def stage(base, sam, output, manifest):
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name, info in manifest["files"].items():
            src = {"kestrel": base, "sam3": sam, "recipe": HERE}[info["source"]] / info["source_path"]
            dst = output / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst, follow_symlinks=True)
            except OSError:
                shutil.copyfile(src, dst)
        shutil.copyfile(HERE / "MANIFEST.json", output / "MANIFEST.json")
        verify(output, manifest)
    except Exception:
        shutil.rmtree(output)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--sam", type=Path, help="Path to the exported SAM folder containing model.safetensors")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((HERE / "MANIFEST.json").read_text())
    if args.verify_only:
        verify(args.output, manifest)
    elif args.base and args.sam:
        stage(args.base, args.sam, args.output, manifest)
    else:
        parser.error("--base and --sam are required unless --verify-only is set")
    print(f"Verified {len(manifest['files'])} assets in {args.output}")
