"""Direct use of PerturbDiff's PlModel, matched controls and official DDIM."""
import logging
import sys
import time
import numpy as np
import torch
from course.assets import FILES, ROOT, verify


def load():
    from src.models import PlModel
    from pathlib import Path
    # The only pickle/Lightning inputs permitted here are pinned publisher files.
    for name, sha in FILES.items():
        if not name.endswith(".zst"):
            verify(ROOT / Path(name).name, sha)
    # The official file stores a NumPy 2 scalar. NumPy 1.26 uses the old module path.
    if np.__version__.startswith("1."):
        import numpy.core.multiarray as ma
        sys.modules.setdefault("numpy._core.multiarray", ma)
    ckpt = torch.load(ROOT / "from_scratch_replogle.ckpt", map_location="cpu",
                      weights_only=False, mmap=True)
    h = ckpt["hyper_parameters"]
    cov = h["cov_encoding_cfg"]
    cov.celltype_embedding_path = str(ROOT / "new_all_emb.pkl")
    cov.replogle_gene_embedding_path = str(ROOT / "replogle_gene_emb_dict_perturbation_emb_dict.pkl")
    net = PlModel(cov, h["model_cfg"], logging.getLogger("course"), h["optimizer_cfg"],
                  h["trainer_cfg"], ["test"])
    net.load_state_dict(ckpt["state_dict"], strict=True)
    assert net.gene_embedding is None and net.model.output_size == 2000
    assert net.model_cfg.steps == 1000 and not net.model_cfg.rescale_timesteps
    print("strict load OK | ckpt step", ckpt["global_step"], "|", net.model_cfg.noise_schedule,
          "| parameters", sum(p.numel() for p in net.parameters()), flush=True)
    return net.eval().requires_grad_(False).cuda()


def inputs(part, single=False):
    ctrl = dict(np.load(ROOT / "ctrl.npz", allow_pickle=False))
    truth = dict(np.load(ROOT / (part + ".npz"), allow_pickle=False))
    groups = []
    for gene in sorted(set(truth["gene"])):
        g = truth["gene"] == gene
        for batch in sorted(set(truth["batch"][g])):
            ids = np.where(g & (truth["batch"] == batch))[0]
            for start in range(0, len(ids), 32):
                groups.append((gene, batch, ids[start:start+32]))
        if single:
            break
    pool = {b: np.flatnonzero(ctrl["batch"] == b) for b in set(ctrl["batch"])}
    assert all(b in pool for _, b, _ in groups), "need matched HepG2 controls"
    return ctrl, truth, groups, pool


def tensors(net, groups, pool, ctrl, seed):
    # Draws depend only on metadata, never on perturbed expression.
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(pool[b], 32, replace=True) for _, b, _ in groups])
    matched = torch.from_numpy(ctrl["x"][idx]).cuda()
    c = net.cov_encoding_cfg
    def encode(values):
        return torch.tensor(values, device="cuda", dtype=torch.long)[:, None].expand(-1, 32)
    batch = dict(cov_pert=encode([c.pert_dict[g] for g, _, _ in groups]),
                 cov_celltype=encode([c.cell_type_dict["hepg2"]] * len(groups)),
                 cov_batch=encode([c.batch_dict["replogle_" + b] for _, b, _ in groups]))
    cond = dict(batch_emb=net._encode_covariates(batch), cont_emb=matched, gene_emb=None,
                ds_name=["replogle"] * len(groups))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return cond, torch.randn(matched.shape, generator=gen, device="cuda")


def official(net, cond, noise):
    return net.diffusion.ddim_sample_loop(net.model, noise.shape, self_condition=cond,
        noise=noise, clip_denoised=True, start_time=100, eta=0., guidance_strength=1.)[0]


@torch.inference_mode()
def smoke(net):
    ctrl, truth, groups, pool = inputs("validation", single=True)
    cond, z = tensors(net, groups, pool, ctrl, 2026)
    print("validation", groups[0][0], "| sets", len(groups), "| device", torch.cuda.get_device_name())
    t0 = time.perf_counter()
    out = official(net, cond, z).cpu().numpy()
    pred = np.concatenate([x[:len(row)] for x, (_, _, row) in zip(out, groups)])
    y = truth["x"][np.concatenate([row for _, _, row in groups])]
    assert np.isfinite(pred).all() and pred.shape == y.shape
    print("official DDIM 99..0 | n", len(y), "| s", round(time.perf_counter()-t0, 3),
          "| mean RMSE", float(np.mean((pred.mean(0)-y.mean(0))**2)**0.5),
          "| std ratio", float(pred.std(0).mean()/y.std(0).mean()), flush=True)
    if torch.cuda.is_bf16_supported():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            alt = official(net, cond, z).cpu().numpy()
        approx = np.concatenate([x[:len(row)] for x, (_, _, row) in zip(alt, groups)])
        assert np.isfinite(approx).all()
        print("same noise, BF16 | mean RMSE", float(np.mean((approx.mean(0)-y.mean(0))**2)**0.5),
              "| std ratio", float(approx.std(0).mean()/y.std(0).mean()), flush=True)
    return cond, z, out


if __name__ == "__main__":
    smoke(load())
