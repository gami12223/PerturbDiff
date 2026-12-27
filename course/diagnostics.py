"""Secondary diagnostics. Decompose empirical ED and vary the diagonal convention."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from course.assets import ROOT
from course.metrics import NAMES


def compare(y, pred):
    n = len(y)
    assert n > 1 and pred.shape == y.shape
    a,b = y.astype(float),pred.astype(float)
    cross = 2*cdist(a,b).mean()
    real, generated = pdist(a).mean(),pdist(b).mean()
    diagonal = (real+generated)/n
    u = cross-real-generated
    return dict(cross_twice=cross,within_observed=real*(1-1/n),
                within_predicted=generated*(1-1/n),ed_off_diagonal=u,
                diagonal_contribution=diagonal,sd_ratio=b.std(0).mean()/a.std(0).mean(),
                nonzero_real=(a>0).mean(),nonzero_generated=(b>0).mean())


def diagnose(root):
    meta=json.loads((root/"run.json").read_text(encoding="utf8"))
    part,seed=meta["part"],meta["seed"]
    data=dict(np.load(ROOT/(part+".npz"),allow_pickle=False))
    estimates={k:np.load(ROOT/"predictions"/(part+"-"+str(seed))/(k+".npy"),mmap_mode="r")
               for k in NAMES}
    rows=[]
    scores=pd.read_csv(root/"scores.csv")
    for r in scores.itertuples(index=False):
        sel=data["gene"]==r.gene
        assert sel.sum()==r.n
        d=compare(10*data["x"][sel],10*estimates[r.method][sel])
        np.testing.assert_allclose(d["ed_off_diagonal"]+d["diagonal_contribution"],r.energy,atol=1e-10)
        rows.append(dict(gene=r.gene,n=r.n,method=r.method,**d))
    df=pd.DataFrame(rows)
    df.to_csv(root/"diagnostics.csv",index=False)
    agg=df.drop(columns=["gene","n"]).groupby("method").mean().loc[NAMES]
    print(agg.round(6).to_string())
    agg.to_csv(root/"diagnostic_means.csv")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    diagnose(ap.parse_args().root)
