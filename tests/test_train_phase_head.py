import numpy as np

from rc.train.phase_head import PhaseHead, save, train


def test_phase_head_learns_and_numpy_inference_matches(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 20)).astype(np.float32)
    y = (x[:, 12] > 0).astype(np.int64) * 2 + (x[:, 0] > 0).astype(np.int64)   # 4 separable classes
    m = train(x, y, epochs=40)
    assert m["val_acc"] > 0.9
    save(m, tmp_path)
    ph = PhaseHead(tmp_path)
    pred = np.array([np.argmax(ph.probs(v)) for v in x[:300]])
    assert (pred == y[:300]).mean() > 0.9
