"""Verify published inputs before unpacking any model or data."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import requests

ROOT = Path(os.getenv("PD_INPUTS", "inputs"))
DATA = "datasets/katarinayuan/PerturbDiff_data/resolve/10654f24cfb539d619e8221ec61eb7e878364cec/perturb_data/"
MODEL = "katarinayuan/PerturbDiff_release_ckpt/resolve/c33e578bf50445ce2516198a97bbef787bde6425/"
FILES = {
    MODEL + "from_scratch_replogle.ckpt": "e5ecc7c064133bcf1f10ee58765a744bd5e9d33fafc66c976d4f87467f9e4d8d",
    DATA + "gene_names/replogle_gene_emb_dict_perturbation_emb_dict.pkl": "8c43bce711e34b4b7cb27541e1dc654d54d01a0efb225993b5c396124c4a7574",
    DATA + "meta_data/new_all_emb.pkl": "e29b1213fc95a72d5f4402920291d26125f07b22b3ab74d414f500fe8811d99a",
    DATA + "selected_genes/replogle_real_selected_genes.pkl": "e2c1ddfb36b1e9c11ad3320ba7c6d57551a895b7203d51f8c80d2bee350dae79",
    DATA + "finetune_data/nadig_processed_data/replogle.h5ad.zst": "5f42388fff4a50414e67bc1b5b3685208a3b1b0b92920a6eb87bf1004e8976d8",
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("SHA256 mismatch on " + path.name)


def prepare(fetch=False):
    ROOT.mkdir(exist_ok=True, parents=True)
    for key, expected in FILES.items():
        path = ROOT / Path(key).name
        if fetch and not path.is_file():
            tmp = path.with_suffix(path.suffix + ".download")
            with requests.get("https://huggingface.co/" + key, stream=True, timeout=180) as r:
                r.raise_for_status()
                with tmp.open("wb") as out:
                    for part in r.iter_content(2 << 20):
                        out.write(part)
            verify(tmp, expected)
            tmp.rename(path)
        verify(path, expected)
        print("verified", path.name, flush=True)
    import zstandard
    target = ROOT / "replogle.h5ad"
    if not target.exists():
        tmp = ROOT / "replogle.h5ad.tmp"
        with (ROOT / "replogle.h5ad.zst").open("rb") as source, tmp.open("wb") as out:
            with zstandard.ZstdDecompressor().stream_reader(source) as reader:
                shutil.copyfileobj(reader, out, 4 << 20)
        if tmp.stat().st_size != 22297813040:
            raise ValueError("unexpected uncompressed size")
        tmp.rename(target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    prepare(ap.parse_args().download)
