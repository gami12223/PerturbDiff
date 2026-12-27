"""Statistics on independent evaluation units (one row per perturbation and method)."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

NAMES = ["upstream", "uniform", "unit", "control", "copy"]
METRICS = ["energy", "rmse", "delta_r", "sd_mae", "nz_gap"]


def within(a):
    return 2 * pdist(a).sum() / len(a)**2


def measure(y, pred, reference):
    # Rows are unpaired cells. No term assumes cell-wise correspondence.
    a, b = y.astype(float), pred.astype(float)
    actual, fitted = a.mean(axis=0), b.mean(axis=0)
    u, v = actual-reference, fitted-reference
    u, v = u-u.mean(), v-v.mean()
    den = np.linalg.norm(u)*np.linalg.norm(v)
    return dict(energy=2*cdist(a,b).mean()-within(a)-within(b),
                rmse=np.sqrt(np.mean((actual-fitted)**2)),
                delta_r=(u@v)/den if den else np.nan,
                sd_mae=np.mean(np.abs(a.std(0)-b.std(0))),
                nz_gap=abs(np.mean(a>0)-np.mean(b>0)))


def score(truth, estimates, reference):
    records = []
    genes = truth["gene"]
    for g in sorted(set(genes)):
        idx = np.flatnonzero(genes == g)
        for name, x in estimates.items():
            m = measure(10*truth["x"][idx], 10*x[idx], 10*reference)
            records.append(dict(gene=g, method=name, n=len(idx), **m))
    return pd.DataFrame(records)


def summarize(df):
    means = df.groupby("method")[METRICS].mean().loc[NAMES]
    effects = []
    for metric in METRICS:
        wide = df.pivot(index="gene",columns="method",values=metric)
        for other in NAMES:
            if other == "control":
                continue
            diff = (wide.control-wide[other]).dropna().to_numpy()
            rng = np.random.default_rng(712)
            samples = rng.choice(diff, (5000,len(diff)), replace=True).mean(1)
            low, high = np.percentile(samples, [2.5,97.5])
            effects.append(dict(metric=metric, other=other, n=len(diff), diff=diff.mean(), lo=low, hi=high,
                win_fraction=np.mean(diff>0 if metric=="delta_r" else diff<0)))
    return means, pd.DataFrame(effects)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    root = Path(sys.argv[1] if len(sys.argv)>1 else "results/test")
    df = pd.read_csv(root/"scores.csv")
    means, effects = summarize(df)
    pd.testing.assert_frame_equal(means, pd.read_csv(root/"means.csv", index_col=0),
                                  atol=1e-9, rtol=1e-8)
    pd.testing.assert_frame_equal(effects, pd.read_csv(root/"paired.csv"), atol=1e-9,rtol=1e-8)
    print(means, "\n", effects[effects.metric=="energy"].to_string(index=False))
    print("PASS | all aggregate statistics and paired intervals verified")
