"""Small, deterministic mechanics checks without benchmark data or model files."""
import numpy as np
import torch
from types import SimpleNamespace
from src.models import create_diffusion
from course.schedule import Respaced, grid, spread


class Toy(torch.nn.Module):
    model_cfg = SimpleNamespace(p_drop_control=0, cutoff=1e-4)
    model_name = "Cross_DiT"

    def forward(self, x, ctrl, t, self_condition):
        return {"x":(x[...,:3]*0.2 + ctrl[...,:3]*0.1 + t[...,None]/1000 + 0.2).relu()}


def check():
    base = create_diffusion(SimpleNamespace(learn_sigma=False,noise_schedule="linear",steps=1000,
        noise_schedule_gamma=.3,use_kl=False,rescale_learned_sigmas=False,sigma_small=False,
        rescale_timesteps=False,predict_xstart=True))
    s = spread(np.array([[1,0],[3,0],[12,0],[14,0]]),np.array([1,1,2,2]))
    np.testing.assert_allclose(s, [2**.5,0])
    for mode in ("upstream","uniform","unit","control"):
        ids = grid(base.alphas_cumprod, mode, s)
        assert len(np.unique(ids))==100 and ids[0]==0 and ids[-1]==(99 if mode=="upstream" else 999)
        d = Respaced(base,ids,"cpu")
        assert torch.equal(d._scale_timesteps(torch.arange(100)),torch.from_numpy(ids))
        assert np.all(grid(base.alphas_cumprod, mode, s, 1000)==np.arange(1000))
    torch.manual_seed(17)
    noise=torch.randn(2,4,3)
    def simulate(d):
        return d.ddim_sample_loop(Toy(),noise.shape,noise=noise,start_time=100,
            device="cpu",self_condition={"cont_emb":torch.ones_like(noise)})[0]
    torch.testing.assert_close(simulate(base),simulate(Respaced(base,np.arange(100),"cpu")),atol=1e-6,rtol=1e-6)
    print("PASS: pooled spread, grids, exact alpha/time remap, full grid, upstream parity")


if __name__=="__main__":
    check()
