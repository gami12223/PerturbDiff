"""Read the original X_hvg view in bounded chunks. No fitting on test cells."""
from pathlib import Path
import h5py
import numpy as np
import yaml
from scipy.sparse import csr_matrix
from course.assets import ROOT

SPLIT = Path("configs/data/perturb_data/replogle.yaml")


def column(h5, key):
    d = h5["obs/" + key]
    if isinstance(d, h5py.Dataset):
        return d[:].astype(str)
    codes = d["codes"][:]
    assert codes.min() >= 0
    return d["categories"][:].astype(str)[codes]


def select(h5, keep):
    x = h5["obsm/X_hvg"]
    blocks = []
    for a in range(0, len(keep), 2048):
        b = min(len(keep), a + 2048)
        mask = keep[a:b]
        if not mask.any():
            continue
        if isinstance(x, h5py.Dataset):
            block = x[a:b][mask]
        else:
            assert x.attrs["encoding-type"] == "csr_matrix"
            ptr = x["indptr"][a:b+1]
            sl = slice(ptr[0], ptr[-1])
            block = csr_matrix((x["data"][sl], x["indices"][sl], ptr - ptr[0]),
                               shape=(b-a, 2000))[mask].toarray()
        # src/data/dataset/dataset_core.py collate, README COMMON_TRAIN_RUNTIME
        blocks.append(block.astype(np.float32) / 10)
    return np.concatenate(blocks)


def build():
    cfg = yaml.safe_load(SPLIT.read_text(encoding="utf8"))
    valid, test = (cfg["holdout_pert"][s] for s in ("validation", "test"))
    assert not set(valid).intersection(test)
    with h5py.File(ROOT / "replogle.h5ad", "r") as h:
        line, gene, batch = [column(h, cfg[k]) for k in ("cell_line_key", "pert_col", "perturbseq_batch_col")]
        target = np.isin(line, cfg["holdout_celltype"])
        is_ctrl = gene == cfg["control_pert"]
        masks = {"ctrl": target & is_ctrl, "validation": target & np.isin(gene, valid),
                 "test": target & np.isin(gene, test)}
        train = ~(is_ctrl | masks["validation"] | masks["test"])
        print("train", train.sum(), "all controls", is_ctrl.sum(), "total", len(line))
        assert train.sum() + is_ctrl.sum() + masks["validation"].sum() + masks["test"].sum() == len(line)
        for part, mask in masks.items():
            data = select(h, mask)
            assert data.shape == (int(mask.sum()), 2000) and np.isfinite(data).all()
            print(part, data.shape, len(set(gene[mask])), "perturbations,", len(set(batch[mask])), "batches")
            np.savez(ROOT / (part + ".npz"), x=data, gene=gene[mask], batch=batch[mask], row=np.where(mask)[0])
    for name, expected in zip(("ctrl", "validation", "test"), (4976, 4825, 26878)):
        assert masks[name].sum() == expected, (name, masks[name].sum(), expected)


if __name__ == "__main__":
    build()
