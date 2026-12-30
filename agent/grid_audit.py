"""Rebuild the post-hoc grid diagnostic from controls. No model or treated inputs."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np

from course.assets import ROOT
from course.schedule import grid, spread
from src.models.diffusion.diffusion_schedules import get_named_beta_schedule

BASE = Path(__file__).resolve().parents[1]
TABLE = BASE / "agent/grid_audit.csv"


def positions(alpha, scales, count):
    """Report 3.2, independently using arctan rather than the sampler's atan2."""
    s = scales[scales > 0]
    if not len(s) or not np.all((alpha > 0) & (alpha < 1)):
        raise ValueError("invalid signal or variance")
    numerator = np.sqrt(1 - alpha[:, None])
    denominator = np.sqrt(alpha[:, None]) * s
    angles = np.arctan(numerator / denominator)
    np.testing.assert_allclose(angles, np.arctan2(numerator, denominator),
                               rtol=1e-14, atol=1e-15)
    step = np.sqrt(np.mean(np.diff(angles, axis=0) ** 2, axis=1))
    length = np.r_[0., step.cumsum()]
    targets = np.interp(np.linspace(0, length[-1], count), length, np.arange(len(alpha)))
    return targets


def build():
    meta = json.loads((BASE / "results/test/run.json").read_text(encoding="utf8"))
    with np.load(ROOT / "ctrl.npz", allow_pickle=False) as data:
        sd = spread(data["x"], data["batch"])
    np.testing.assert_allclose(np.quantile(sd, [0, .25, .5, .75, 1]),
                               meta["control_sd_quantiles"], rtol=1e-10)
    alpha = np.cumprod(1 - get_named_beta_schedule("linear", 1000))
    k = meta["steps"]
    cols = {"order": range(k)}
    for name, scale in (("unit", np.ones(1)), ("control", sd),
                        ("median", np.array([np.median(sd)]))):
        target = positions(alpha, scale, k)
        ids = grid(alpha, "unit" if name == "unit" else "control", scale, k)
        if name != "median":
            np.testing.assert_array_equal(ids[::-1], meta["timesteps_descending"][name])
        np.testing.assert_array_equal(ids, grid(alpha, "control", scale[::-1], k))
        cols[name + "_target"] = [f"{x:.7f}" for x in target]
        cols[name] = ids
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(cols.keys())
    writer.writerows(zip(*cols.values()))
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the grid table")
    args = parser.parse_args()
    table = build()
    if args.write:
        TABLE.write_bytes(table.encode("utf8"))
    if TABLE.read_text(encoding="utf8") != table:
        raise SystemExit("grid_audit.csv differs from control-derived positions")
    print("PASS | arctan, permutation and published grids verified. Median grid only, no predictions.")
