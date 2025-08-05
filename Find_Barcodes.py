#!/usr/bin/env python3
"""
Barcode ⇄ vector matcher

For every <dataset>/<tech> pair it
1. opens the root-level H5 file (barcodes as keys)  
2. opens the concatenated Zarr (vectors under identical keys)  
3. keeps only barcodes that exist in the Zarr  
4. writes barcodes/<dataset>_<tech>_found_barcodes.csv

Assumptions
-----------
Directory structure already produced by the earlier scripts:
ROOT/
├─ data-processed/
│   ├─ HEST-1k/{ST.h5, Visium.h5}
│   └─ STimage-1K4M/{ST.h5 , crop/Visium.h5}
└─ data-training-refs-workflow/
    ├─ HEST-1k/Visium/HEST-combined-unified-Visium.zarr
    └─ STimage-1K4M/{ST,Visium}/STimage-combined-unified-<tech>.zarr
"""

import multiprocessing as mp
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import h5py
from gene_utils import ZarrReader   # <- your own helper

# ------------------------------------------------------------------#
# 1.  Config
# ------------------------------------------------------------------#
DATASETS = ["HEST-1k", "STimage-1K4M"]
TECHS    = ["ST", "Visium"]

PROCESSED_ROOT = Path("./data-processed-workflow")
TRAINREF_ROOT  = Path("./data-training-refs-workflow")
OUT_DIR        = Path("./barcodes-workflow")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_JOBS = max(1, mp.cpu_count() - 1)


# ------------------------------------------------------------------#
# 2.  Path helpers
# ------------------------------------------------------------------#
def h5_path(dataset: str, tech: str) -> Path:
    """Return the first existing H5 path tried in priority order."""
    candidates = [
        PROCESSED_ROOT / dataset / "ST.h5",
        PROCESSED_ROOT / dataset / "crop" / f"{tech}.h5",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"H5 file for {dataset}/{tech} not found.")

def zarr_path(dataset: str, tech: str) -> Path:
    prefix = "HEST" if dataset.startswith("HEST") else "STimage"
    path   = TRAINREF_ROOT / dataset / tech / f"{prefix}-combined-unified-{tech}.zarr"
    if not path.exists():
        raise FileNotFoundError(f"Zarr store missing: {path}")
    return path


# ------------------------------------------------------------------#
# 3.  Worker initialiser + worker fn
# ------------------------------------------------------------------#
global_reader = None  # one per process

def init_reader(store: Path):
    global global_reader
    global_reader = ZarrReader(store)

def keep_if_present(key: str):
    try:
        # Check for the key as-is
        global_reader.get_vector(key)  # only for existence check
        return key
    except KeyError:
        # If not found, try appending .png suffix
        try:
            global_reader.get_vector(key.replace(".png", ""))  # only for existence check
            return key
        except KeyError:
            return None


# ------------------------------------------------------------------#
# 4.  Main matching routine
# ------------------------------------------------------------------#
def match_barcodes(dataset: str, tech: str):
    hp  = h5_path(dataset, tech)
    zp  = zarr_path(dataset, tech)
    out = OUT_DIR / f"{dataset}_{tech}_found_barcodes.csv"

    # print(f"\n[{dataset}:{tech}]  H5={hp.name}  Zarr={zp.name}")

    with h5py.File(hp, "r") as f:
        barcodes = list(f.keys())

    print(barcodes[:5], "…", barcodes[-5:])  # show first and last 5 barcodes

    with mp.Pool(N_JOBS, initializer=init_reader, initargs=(zp,)) as pool:
        kept = list(
            tqdm(
                (x for x in pool.imap_unordered(keep_if_present, barcodes) if x),
                total=len(barcodes),
                desc=f"{dataset}-{tech}",
            )
        )

    pd.DataFrame(kept, columns=["Barcode"]).to_csv(out, index=False)
    print(f"  ↳ {len(kept):>6} / {len(barcodes)} barcodes saved ➜ {out}")


# ------------------------------------------------------------------#
# 5.  Drive everything
# ------------------------------------------------------------------#
def main():
    for ds in DATASETS:
        for tech in TECHS:
            try:
                match_barcodes(ds, tech)
            except FileNotFoundError as e:
                print(f"[skip] {e}")

if __name__ == "__main__":
    main()
