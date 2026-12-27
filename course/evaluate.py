"""One shared set plan per seed. Each mode receives the same control draws and noise."""
import argparse
import datetime
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from course.assets import ROOT
from course.frozen import inputs, load, official, tensors
from course.metrics import NAMES, score, summarize
from course.schedule import grid, Respaced, spread


@torch.inference_mode()
def evaluate(net, part, seed, batch_size, dest, preview=False):
    began = time.perf_counter()
    ctrl, truth, groups, pool = inputs(part, preview)
    n = len(truth["gene"])
    idx = np.concatenate([g[2] for g in groups])
    assert len(idx)==len(set(idx))
    assert preview or np.array_equal(np.sort(idx),np.arange(n))
    print(f"{part} | {len(set(truth['gene'][idx]))} perturbations | {len(idx)} cells | "
          f"{len(groups)} sets x 32 | 2000 genes | seed {seed} | batch {batch_size}", flush=True)
    paths = {}
    sd = spread(ctrl["x"], ctrl["batch"])
    for mode in NAMES[:-1]:
        paths[mode] = grid(net.diffusion.alphas_cumprod,mode,sd)
    run = ROOT / "predictions" / (part + "-" + str(seed))
    if not preview:
        dest.mkdir(exist_ok=True,parents=True)
        run.mkdir(exist_ok=True,parents=True)
    details = {"device":torch.cuda.get_device_name(), "torch":str(torch.__version__),
               "cuda":torch.version.cuda, "python":platform.python_version(),
               "seed":seed,"part":part,"sets":len(groups),"real_cells":len(idx),
               "n_genes":2000,"set_size":32,"steps":100,"cfg":1,"eta":0,
               "precision":"CUDA autocast bfloat16, float32 sampler state",
               "control_sd_quantiles":np.quantile(sd,[0,.25,.5,.75,1]).tolist(),
               "timesteps_descending":{k:v[::-1].tolist() for k,v in paths.items()},
               "batch_size":batch_size,"seconds":{},"peak_MiB":{}}
    # All scoring is deferred until every mode has finished.
    estimates = {}
    for mode in NAMES:
        result = np.full((n,2000), np.nan, np.float32)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        diffusion = None if mode in ("upstream","copy") else Respaced(net.diffusion,paths[mode],"cuda")
        for a in range(0,len(groups),batch_size):
            sub = groups[a:a+batch_size]
            cond, noise = tensors(net, sub, pool, ctrl, seed+a)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                if mode == "copy":
                    pred = cond["cont_emb"]
                elif mode == "upstream":
                    pred = official(net,cond,noise)
                else:
                    pred = diffusion.ddim_sample_loop(net.model, noise.shape, self_condition=cond,
                        noise=noise, clip_denoised=True, start_time=100, eta=0., guidance_strength=1.)[0]
            values = pred.float().cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError((part, mode, a))
            for x, (_, _, ids) in zip(values,sub):
                result[ids] = x[:len(ids)]
            if a==0 or (a//batch_size+1)%10==0 or a+len(sub)==len(groups):
                print(f"{mode:9s} {a+len(sub):5d}/{len(groups)} | {time.perf_counter()-start:.1f} s",flush=True)
        details["seconds"][mode] = round(time.perf_counter()-start,3)
        details["peak_MiB"][mode] = round(torch.cuda.max_memory_allocated()/2**20,1)
        assert np.isfinite(result[idx]).all() and result[idx].min()>=0
        if not preview:
            np.save(run/(mode+".npy"), result)
        estimates[mode] = result
    if preview:
        truth = {k:v[idx] for k,v in truth.items()}
        estimates = {k:v[idx] for k,v in estimates.items()}
    df = score(truth,estimates,ctrl["x"].mean(0))
    means, effects = summarize(df)
    print(means.to_string(float_format=lambda x:f"{x:.6f}"),flush=True)
    print(effects[effects.metric=="energy"].round(6).to_string(index=False),flush=True)
    details["wall_s"] = round(time.perf_counter()-began,2)
    details["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if not preview:
        df.to_csv(dest/"scores.csv", index=False)
        means.to_csv(dest/"means.csv")
        effects.to_csv(dest/"paired.csv", index=False)
        (dest/"run.json").write_text(json.dumps(details,indent=2)+"\n",encoding="utf8")
    print("wall",details["wall_s"],"s | peak",max(details["peak_MiB"].values()),"MiB",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part",choices=("validation","test","preview","both"))
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--out",type=Path,default=Path("runs"))
    a = p.parse_args()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This protocol needs BF16-capable CUDA hardware.")
    torch.manual_seed(a.seed)
    print("Python",platform.python_version(),"torch",torch.__version__,"CUDA",torch.version.cuda,
          torch.cuda.get_device_name(),flush=True)
    model = load()
    parts = ["validation","test"] if a.part=="both" else ["validation" if a.part=="preview" else a.part]
    for part in parts:
        evaluate(model,part,a.seed,a.batch,a.out/part,a.part=="preview")
