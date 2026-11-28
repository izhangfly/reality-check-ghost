"""`accelerate launch` entry for multi-GPU policy training: every process runs the same TrainSpec (rc/train/modal_app.py)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rc.train.train import TrainSpec, run  # noqa: E402

if __name__ == "__main__":
    run(TrainSpec(**json.loads(Path(sys.argv[1]).read_text())), portal=False)
