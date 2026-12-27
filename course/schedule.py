"""Control-scaled angular path on the original diffusion clock."""
import numpy as np
import torch
from src.models.diffusion.diffusion_core import GaussianDiffusion


def spread(x, batch):
    """Pooled within-batch SD. No access to a treated cell."""
    ss = np.zeros(x.shape[1], dtype=np.float64)
    df = 0
    for name in np.unique(batch):
        block = x[batch == name].astype(np.float64)
        ss += ((block - block.mean(axis=0)) ** 2).sum(axis=0)
        df += len(block) - 1
    if df < 1 or not np.isfinite(ss).all() or ss.max() <= 0:
        raise ValueError("no within-batch variation")
    return np.sqrt(ss / df)


def grid(alpha, mode, scales, k=100):
    """Ascending selected indices. The DDIM loop reverses this array."""
    n = len(alpha)
    if not 2 <= k <= n:
        raise ValueError(k)
    if mode == "upstream":
        return np.arange(k)
    if mode == "uniform":
        return np.rint(np.linspace(0, n-1, k)).astype(int)
    if mode not in ("unit", "control"):
        raise ValueError(mode)
    s = np.asarray(scales if mode == "control" else [1.0])
    s = s[s > 0]   # constant coordinates have no change in angle
    if not len(s) or not np.isfinite(s).all():
        raise ValueError("invalid scales")
    theta = np.arctan2(np.sqrt(1-alpha[:,None]), np.sqrt(alpha[:,None])*s)
    length = np.r_[0., np.cumsum(np.sqrt(np.mean(np.diff(theta, axis=0)**2, axis=1)))]
    # Reserve one distinct training index for each remaining update.
    wanted = np.interp(np.linspace(0, length[-1], k), length, np.arange(n))
    idx = [0]
    for j in range(1,k-1):
        idx.append(int(np.clip(np.rint(wanted[j]), idx[-1]+1, n-k+j)))
    return np.array(idx+[n-1])


class Respaced(GaussianDiffusion):
    """Keep original cumulative signal levels and pass original time IDs to DiT."""

    def __init__(self, base, ids, device):
        ids = np.asarray(ids, dtype=np.int64)
        if ids[0] != 0 or ids[-1] >= base.num_timesteps or not (np.diff(ids) > 0).all():
            raise ValueError("bad grid")
        assert not base.rescale_timesteps
        a = base.alphas_cumprod[ids]
        # Eq. (34). Beta' must skip the omitted steps, not just change the time label.
        super().__init__(betas=1.-a/np.r_[1.,a[:-1]], model_mean_type=base.model_mean_type,
                         model_var_type=base.model_var_type, loss_type=base.loss_type)
        np.testing.assert_allclose(self.alphas_cumprod, a, atol=2e-15, rtol=2e-12)
        self.ids = torch.tensor(ids, device=device)

    def _scale_timesteps(self, t):
        return self.ids[t]
