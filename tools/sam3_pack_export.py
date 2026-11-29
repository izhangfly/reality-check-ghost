"""Stage the SAM 3 image detector from a locally obtained, verified full snapshot."""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np


OFFICIAL_REV = "3c879f39826c281e95690f02c7821c4de09afae7"
OFFICIAL_SHA256 = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"
OFFICIAL_SIZE = 3_439_938_512
OFFICIAL_BLOBS = {
    "LICENSE": "16ee5f6318102430087a4a779f04417a21d7cd18",
    "config.json": "3e600e765b0f1b4c52680aed9ad242c9a90f7ed1",
    "merges.txt": "76e821f1b6f0a9709293c3b6b51ed90980b3166b",
    "processor_config.json": "9d3bd6df8a54852cd56087a3ae019cce051de2b2",
    "special_tokens_map.json": "cf0682d6de72c1547f41b4f6d7c59f62deffef94",
    "tokenizer.json": "bd1e367764006ad6a2249b1dcc0b20879c7c211f",
    "tokenizer_config.json": "1f20c0274c5d4581b5ccdcbdddd7a22729b5c57b",
    "vocab.json": "182766ce89b439768edadda342519f33802f5364",
}
CHUNK_SIZE = 8 * 1024 * 1024
PREFIX = "detector_model."


def export(source: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    metadata = {name: (source / name).read_bytes() for name in OFFICIAL_BLOBS}
    for name, data in metadata.items():
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != OFFICIAL_BLOBS[name]:
            raise ValueError(f"{name} does not match the published Meta SAM 3 snapshot")
    detector = json.loads(metadata.pop("config.json"))["detector_config"]
    detector.update(architectures=["Sam3Model"], dtype="float16")
    weights = source / "model.safetensors"
    if weights.stat().st_size != OFFICIAL_SIZE:
        raise ValueError("Source checkpoint size does not match Meta's published checkpoint")

    output.parent.mkdir(parents=True, exist_ok=True)
    working = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        for name, data in metadata.items():
            (working / name).write_bytes(data)
        (working / "config.json").write_text(json.dumps(detector, indent=2, sort_keys=True) + "\n")
        stats = _write_detector(weights, working / "model.safetensors")
        (working / "NOTICE.md").write_text(
            "# Meta SAM 3 image detector\n\n"
            "Uses SAM 3 from Meta. This folder is distributed under the accompanying SAM License.\n\n"
            f"[Official Hugging Face snapshot](https://huggingface.co/facebook/sam3/tree/{OFFICIAL_REV})\n\n"
            f"Original `model.safetensors` SHA-256 `{OFFICIAL_SHA256}`. "
            "This derivative retains the image detector tensors in FP16 and the detector configuration. "
            "The video tracker is omitted. Processor and tokenizer files are included unmodified.\n\n"
            f"Packaged `model.safetensors` SHA-256 `{stats['sha256']}`.\n"
        )
        working.chmod(0o755)
        working.rename(output)
    finally:
        if working.exists():
            shutil.rmtree(working)
    return stats


def _write_detector(weights: Path, output: Path) -> dict:
    with weights.open("rb") as source:
        header_size = source.read(8)
        raw_header = source.read(struct.unpack("<Q", header_size)[0])
        tensors = json.loads(raw_header)
        metadata = tensors.pop("__metadata__")
        ordered = sorted(tensors.items(), key=lambda item: item[1]["data_offsets"])
        header = {"__metadata__": metadata}
        input_pos = output_pos = 0
        for name, tensor in ordered:
            start, end = tensor["data_offsets"]
            if start != input_pos or end < start or (end - start) % 4 or tensor["dtype"] != "F32":
                raise ValueError(f"Unexpected source tensor layout for {name}")
            if name.startswith(PREFIX):
                compressed = (end - start) // 2
                header[name.removeprefix(PREFIX)] = {
                    "dtype": "F16", "shape": tensor["shape"], "data_offsets": [output_pos, output_pos + compressed],
                }
                output_pos += compressed
            input_pos = end
        if len(header) != 1469:
            raise ValueError(f"Unexpected number of detector tensors: {len(header) - 1}")

        original_hash = hashlib.sha256(header_size + raw_header)
        detector_hash = hashlib.sha256()
        header_data = json.dumps(header, separators=(",", ":")).encode()
        header_data += b" " * (-len(header_data) % 8)
        prefix = struct.pack("<Q", len(header_data)) + header_data
        with output.open("wb") as target:
            target.write(prefix)
            detector_hash.update(prefix)
            for name, tensor in ordered:
                start, end = tensor["data_offsets"]
                for offset in range(start, end, CHUNK_SIZE):
                    size = min(CHUNK_SIZE, end - offset)
                    data = source.read(size)
                    if len(data) != size:
                        raise ValueError(f"Truncated source tensor {name}")
                    original_hash.update(data)
                    if name.startswith(PREFIX):
                        half = np.frombuffer(data, dtype="<f4").astype("<f2").tobytes()
                        detector_hash.update(half)
                        target.write(half)
        if source.read(1) or original_hash.hexdigest() != OFFICIAL_SHA256:
            raise ValueError("Source checkpoint does not match Meta's published SHA-256")
    return {"sha256": detector_hash.hexdigest(), "bytes": output.stat().st_size, "tensors": len(header) - 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    result = export(args.snapshot, args.output)
    print(json.dumps({**result, "export_s": round(time.perf_counter() - started, 3), "output": str(args.output)}))
