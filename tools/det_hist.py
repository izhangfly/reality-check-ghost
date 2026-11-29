"""Class histogram of an extracted det set: python tools/det_hist.py /path/to/extracted_dir"""
import collections, json, sys
from pathlib import Path
d = Path(sys.argv[1]); names = json.loads((d / "classes.json").read_text())["names"]
inst, imgs, n, empty = collections.Counter(), collections.Counter(), {"train": 0, "val": 0}, 0
for sp in ("train", "val"):
    for f in (d / "labels" / sp).glob("*.txt"):
        n[sp] += 1
        cl = [int(l.split()[0]) for l in f.read_text().splitlines() if l.strip()]
        empty += not cl
        inst.update(cl); imgs.update(set(cl))
print(json.dumps({"frames": n, "empty_label_frames": empty, "instances": {names[k]: v for k, v in sorted(inst.items())},
                  "frames_containing": {names[k]: v for k, v in sorted(imgs.items())}}, indent=1))
