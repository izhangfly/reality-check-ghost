#!/usr/bin/env python3
"""Verify an unauthenticated Hugging Face candidate revision against the staged tree."""

from hashlib import sha1
from pathlib import Path
import sys

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

from stage import sha256


def git_blob(path):
    digest = sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    repo, revision, root = sys.argv[1:]
    root = Path(root)
    api = HfApi(token=False)
    info = api.model_info(repo, revision=revision)
    if info.sha != revision or info.private or info.gated:
        raise RuntimeError("expected this exact immutable revision in a public, ungated model repository")
    tree = {file.path: file for file in api.list_repo_tree(repo, revision=revision, recursive=True)
            if hasattr(file, "blob_id")}
    local = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    if set(tree) != set(local):
        raise ValueError(f"remote/local path mismatch: {sorted(set(tree) ^ set(local))}")
    for name, f in tree.items():
        p = local[name]
        remote_digest = f.lfs.sha256 if f.lfs else f.blob_id
        local_digest = sha256(p) if f.lfs else git_blob(p)
        resolved = get_hf_file_metadata(hf_hub_url(repo, name, revision=revision), token=False)
        if resolved.commit_hash != revision or resolved.etag != remote_digest or resolved.size != f.size:
            raise ValueError(f"public resolve identity mismatch for {name}")
        if local_digest != remote_digest or p.stat().st_size != f.size:
            raise ValueError(f"remote identity mismatch for {name}")
    print(f"Verified public, ungated revision {repo}@{revision}, including {len(tree)} exact file identities")
