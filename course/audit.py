"""Cross-check released cell identities against the upstream holdout lists."""
import json
from pathlib import Path
import argparse
import h5py
import numpy as np
import yaml
from course.prepare import SPLIT, column
from course.assets import ROOT


def audit():
    cfg = yaml.safe_load(SPLIT.read_text(encoding="utf8"))
    with h5py.File(ROOT/"replogle.h5ad", "r") as data:
        line, gene, batch = [column(data,cfg[key]) for key in
                             ("cell_line_key","pert_col","perturbseq_batch_col")]
    target = np.isin(line,cfg["holdout_celltype"])
    ctl = gene==cfg["control_pert"]
    assignments = {}
    for name in ("ctrl","validation","test"):
        z = np.load(ROOT/(name+".npz"))
        sel = z["row"]
        keep = target & (ctl if name=="ctrl" else np.isin(gene,cfg["holdout_pert"][name]))
        np.testing.assert_array_equal(sel,np.flatnonzero(keep))
        np.testing.assert_array_equal(z["batch"],batch[sel])
        np.testing.assert_array_equal(z["gene"],gene[sel])
        assignments[name] = keep
    val,test = assignments["validation"],assignments["test"]
    train = ~ctl & ~val & ~test
    assert not (ctl & (val | test)).any() and not (val & test).any()
    assert not set(gene[train & target]).intersection(gene[val | test])
    assert len(gene)==643413 and train.sum()==572545
    # Exercise the publisher's split function with the same metadata. The default
    # split_control=False appends all controls to each split. Compare treated rows.
    from types import SimpleNamespace
    from src.data.split_strategy import split_tahoe100m
    dm = SimpleNamespace(data_args=SimpleNamespace(split_control=False),
                         all_split_names=["validation","test"])
    lines,li = np.unique(line,return_inverse=True)
    genes,gi = np.unique(gene,return_inverse=True)
    cache = SimpleNamespace(n_cells=len(line),cell_type_categories=lines,cell_type_codes=li,
                            pert_categories=genes,pert_codes=gi)
    official = split_tahoe100m(dm,cache,"pert",cfg,"holdout_pert","random_Perturbseq")
    for split,mask in [("train",train),("validation",val),("test",test)]:
        np.testing.assert_array_equal(official[split],np.r_[np.flatnonzero(mask),np.flatnonzero(ctl)])
    stats = dict(upstream_split_row_match=True,total=int(len(gene)),train_treated=int(train.sum()),controls=int(ctl.sum()),
                 train_target_treated=int((train & target).sum()),
                 train_target_perturbations=len(set(gene[train & target])),
                 controls_target=int((ctl & target).sum()),holdout=cfg["holdout_celltype"])
    for k in ("validation","test"):
        mask = assignments[k]
        seen = set(gene[train & ~target])
        tags, counts = np.unique(gene[mask],return_counts=True)
        names, sizes = np.unique(np.stack([gene[mask],batch[mask]],1),axis=0,return_counts=True)
        assert set(batch[mask])<=set(batch[ctl & target])
        stats[k]=dict(requested_labels=len(set(cfg["holdout_pert"][k])),cells=int(mask.sum()),
                      perturbations=len(tags),batches=len(set(batch[mask])),
                      seen_in_other_lines=len(seen.intersection(tags)),groups=len(sizes),
                      cell_count_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
                      cells_per_group_max=int(sizes.max()),single_cell_groups=int((sizes==1).sum()),
                      sets=int(np.ceil(sizes/32).sum()))
    return stats


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("runs/split.json"))
    a=parser.parse_args()
    report=json.dumps(audit(),indent=2)
    print(report)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(report+"\n",encoding="utf8")
