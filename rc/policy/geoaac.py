"""GeoAAC: geometry-based adaptive action chunking (arXiv 2609.20776), implemented from the paper.

No reference code was released (the authors' GitHub repo holds only the project homepage), so this follows
the equations in Section III:
  Eq. 2  b_k^(t)  = || vec(v^(t+1)_{1:k} - v^(t)_{1:k}) / (dtau_t + eps) ||_2          t = 0..T-2
  Eq. 4  w_t      = sbar_t (1 - sbar_t)^2 / mean_j[ sbar_j (1 - sbar_j)^2 ]           sbar_t = (s_t + s_{t+1})/2, s_t = t/T
  Eq. 5  U~_k     = T * sum_t w_t b_k^(t) / ( sum_t || vec v^(t)_{1:k} ||_2 + eps )
  Eq. 7-8 r_k     = (U~_k - U~_{k-1}) / (|U~_{k-1}| + eps),  e_k = max(r_k, 0)       k = 2..H
  Eq. 9-10 F_k    = cumsum(e)/sum(e); k50 = interpolated median crossing (H if no positive growth)
  Eq. 11-13 q     = min(M(A)/alpha, 1); k_motion = floor(k_min + (1-q)(H-k_min) + 1/2); k* = max(k50, k_motion)

`VelocityRecorder` captures v^(t) from LeRobot's flow-matching heads (SmolVLA, pi0.5) by wrapping the
model's `denoise_step` for one prediction, without modifying LeRobot.
"""
from __future__ import annotations

from typing import Any

import numpy as np

EPS = 1e-6


def stage_weights(T: int) -> np.ndarray:
    """Eq. 4: one weight per denoising transition t = 0..T-2, mean 1."""
    if T < 2:
        return np.ones(0)
    s = np.arange(T + 1) / T
    sbar = (s[:-1] + s[1:]) / 2.0
    raw = sbar[: T - 1] * (1.0 - sbar[: T - 1]) ** 2
    m = raw.mean()
    return raw / m if m > 0 else np.ones(T - 1)


def geometric_profile(vels: np.ndarray, taus: np.ndarray | None = None, eps: float = EPS) -> np.ndarray:
    """vels: (T, H, D) velocity predictions per denoising step. taus: (T,) flow times. Returns U~ (H,)."""
    v = np.asarray(vels, dtype=np.float64)
    T, H = v.shape[0], v.shape[1]
    if T < 2:
        return np.zeros(H)
    taus = np.linspace(0, 1, T, endpoint=False) if taus is None else np.asarray(taus, dtype=np.float64)
    dtau = np.abs(np.diff(taus))[: T - 1]
    w = stage_weights(T)
    dv = (v[1:] - v[:-1]) / (dtau[:, None, None] + eps)                          # (T-1, H, D)
    # prefix norms via cumulative sums of squared entries over the action axis
    b = np.sqrt(np.cumsum((dv ** 2).sum(-1), axis=1))                              # (T-1, H): b_k^(t)
    vnorm = np.sqrt(np.cumsum((v ** 2).sum(-1), axis=1))                           # (T, H): ||v^(t)_{1:k}||
    num = T * (w[:, None] * b).sum(0)
    den = vnorm.sum(0) + eps
    return num / den


def horizon_from_profile(U: np.ndarray, eps: float = EPS) -> tuple[int, np.ndarray]:
    """Eqs. 7-10: median of the cumulative positive relative growth. Returns (k50 in 1..H, F)."""
    H = len(U)
    if H < 2:
        return max(1, H), np.zeros(H)
    r = (U[1:] - U[:-1]) / (np.abs(U[:-1]) + eps)                                   # k = 2..H
    e = np.maximum(r, 0.0)
    tot = e.sum()
    F = np.zeros(H)
    if tot <= 0:
        return H, F
    F[1:] = np.cumsum(e) / tot                                                      # F_1 = 0, F_k for k = 2..H
    for i in range(H - 1):                                                          # i = k - 1
        k = i + 1
        if F[i] == 0.5:
            return k, F
        if F[i] < 0.5 < F[i + 1]:
            khat = k + (0.5 - F[i]) / (F[i + 1] - F[i])
            return int(min(H, max(1, round(khat)))), F
    return H, F


def motion_lower_bound(actions: np.ndarray, H: int, k_min: int = 2, alpha: float = 0.3) -> int:
    """Eqs. 11-12. M(A): joint-space path length of the chunk (rad); small motion keeps a longer minimum."""
    a = np.asarray(actions, dtype=np.float64)
    M = float(np.abs(np.diff(a[:, :6], axis=0)).sum()) if len(a) > 1 else 0.0
    q = min(M / alpha, 1.0) if alpha > 0 else 1.0
    return int(np.floor(k_min + (1 - q) * (H - k_min) + 0.5))


def geoaac_horizon(vels: np.ndarray, actions: np.ndarray, taus: np.ndarray | None = None,
                   horizon: int | None = None, k_min: int = 2, alpha: float = 0.3) -> dict[str, Any]:
    """Full GeoAAC on one prediction. `horizon` truncates the prediction to the first H actions first
    (the paper uses H = 10-16; our runner executes at most 16)."""
    v = np.asarray(vels, dtype=np.float64)
    H = min(v.shape[1], horizon or v.shape[1])
    v = v[:, :H]
    U = geometric_profile(v, taus)
    k50, F = horizon_from_profile(U)
    km = motion_lower_bound(np.asarray(actions)[:H], H, k_min, alpha)
    return {"k": int(max(1, min(H, max(k50, km)))), "k50": int(k50), "k_motion": int(km), "profile": U.tolist()}


class VelocityRecorder:
    """Context manager: record (timestep, velocity) for every denoise_step call of a LeRobot flow model."""

    def __init__(self, policy: Any):
        self.model = None
        for cand in (getattr(policy, "model", None), policy):
            if cand is not None and hasattr(cand, "denoise_step"):
                self.model = cand
                break
        self.vels: list[np.ndarray] = []
        self.times: list[float] = []

    def __enter__(self) -> "VelocityRecorder":
        if self.model is None:
            return self
        orig = self.model.denoise_step

        def wrapped(*args, **kwargs):
            out = orig(*args, **kwargs)
            ts = kwargs.get("timestep", args[-1] if args else None)
            try:
                self.times.append(float(ts.reshape(-1)[0]) if hasattr(ts, "reshape") else float(ts))
            except Exception:  # noqa: BLE001
                self.times.append(float(len(self.times)))
            self.vels.append(out.detach().float().cpu().numpy()[0])
            return out

        self._orig = orig
        self.model.denoise_step = wrapped
        return self

    def __exit__(self, *exc) -> None:
        if self.model is not None and hasattr(self, "_orig"):
            try:
                del self.model.denoise_step          # drop the instance attribute, back to the class method
            except AttributeError:
                self.model.denoise_step = self._orig

    def arrays(self, action_dims: int = 7) -> tuple[np.ndarray, np.ndarray] | None:
        if len(self.vels) < 2:
            return None
        v = np.stack(self.vels)[:, :, :action_dims]
        return v, np.asarray(self.times)
