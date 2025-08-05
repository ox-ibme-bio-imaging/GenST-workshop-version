#!/usr/bin/env python3
"""
Create 5-fold cross-validation splits (train/val/test) for every tissue Zarr,
for both HEST-1k and STimage-1K4M, and both ST and Visium techs.

Assumes:
  • data-training-refs-workflow/<dataset>/<tech>/<tissue>/<dataset_short>-combined-unified-<tech>_<tissue>.zarr
  • barcodes-workflow/<dataset_short>_<tech>_found_barcodes.csv

Outputs:
  • barcodes-workflow/tissue_type_barcodes/<dataset>/<tech>/<dataset_short>--<tech>--<tissue>.csv
    with columns [barcode, slide, fold_1…fold_5] (values ∈ {train,val,test})
"""

from pathlib import Path
import pandas as pd
import numpy as np
import zarr
from sklearn.model_selection import KFold, train_test_split

# ------------------------------------------------------------------#
# 1. Configurable globals
# ------------------------------------------------------------------#
DATASETS = ["HEST-1k", "STimage-1K4M"]
TECHS    = ["ST", "Visium"]

# base folders
TRAINREF_ROOT = Path("./data-training-refs-workflow")
BARCODES_ROOT = Path("./barcodes-workflow")
OUT_ROOT      = BARCODES_ROOT / "tissue_type_barcodes"

# ------------------------------------------------------------------#
# 2. Helper functions
# ------------------------------------------------------------------#
def short_name(dataset: str) -> str:
    return "HEST" if dataset.startswith("HEST") else "STimage"

def barcode_csv_path(dataset: str, tech: str) -> Path:
    sref = short_name(dataset)
    return BARCODES_ROOT / f"{dataset}_{tech}_found_barcodes.csv"

def available_tissues(dataset: str, tech: str) -> list[str]:
    """Scan for tissue subfolders that contain the expected Zarr store."""
    base = TRAINREF_ROOT / dataset / tech
    if not base.exists():
        return []
    sref = short_name(dataset)
    tissues = []
    for tdir in base.iterdir():
        if not tdir.is_dir():
            continue
        candidate = tdir / f"{sref}-combined-unified-{tech}_{tdir.name}.zarr"
        if candidate.exists():
            tissues.append(tdir.name)
    return tissues

def load_and_filter(df: pd.DataFrame, dataset: str, tech: str, tissue: str) -> pd.DataFrame:
    """Keep only rows whose cleaned barcode appears in the tissue Zarr keys."""
    sref = short_name(dataset)
    z_path = TRAINREF_ROOT / dataset / tech / tissue / f"{sref}-combined-unified-{tech}_{tissue}.zarr"
    keys   = zarr.open(z_path, mode="r")["keys"][:].astype(str)
    # print first 5 keys for debugging
    # print(f"  • Found {len(keys)} keys in {z_path} (first 5: {keys[:5]})")
    # clean and extract slide
    df = df.copy()
    # print first 5 barcodes for debugging
    # print(f"  • Original barcodes: {df['Barcode'].head(5).tolist()}")
    if "HEST" in dataset:
        df["barcode_clean"] = df["Barcode"]
        df["slide"] = df["barcode_clean"].apply(lambda x: "_".join(x.split("___")[:-1]))
    else:
        df["barcode_clean"] = df["Barcode"].str.replace(".png", "", regex=False)
        df['slide'] = df['barcode_clean'].apply(lambda x: '_'.join(x.split('_')[:-1]))

    return df[df["barcode_clean"].isin(keys)].reset_index(drop=True)

def add_cv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add fold_1…fold_5 columns with slide-level train/val/test assignment."""
    slides = np.unique(df["slide"])
    kf     = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold_idx, (_, test_idx) in enumerate(kf.split(slides), start=1):
        test_slides = slides[test_idx]
        # carve out val as 12.5% of the remaining slides
        train_slides = np.setdiff1d(slides, test_slides)
        train_sl, val_sl = train_test_split(
            train_slides, test_size=0.125, random_state=42 + fold_idx
        )
        col = f"fold_{fold_idx}"
        df[col] = df["slide"].apply(
            lambda s: (
                "test" if s in test_slides else
                "val"  if s in val_sl      else
                "train"
            )
        )
    return df

# ------------------------------------------------------------------#
# 3. Main per-dataset×tech routine
# ------------------------------------------------------------------#
def process_dataset_tech(dataset: str, tech: str):
    print(f"\n=== {dataset} | {tech} ===")
    barcode_path = barcode_csv_path(dataset, tech)
    if not barcode_path.exists():
        print(f"  ⏭  Missing barcode CSV: {barcode_path}")
        return

    df_barc = pd.read_csv(barcode_path)
    tissues = available_tissues(dataset, tech)
    if not tissues:
        print(f"  ⏭  No tissue Zarrs found under {dataset}/{tech}")
        return

    out_base = OUT_ROOT / dataset / tech
    out_base.mkdir(parents=True, exist_ok=True)

    for tissue in tissues:
        print(f"  • Tissue: {tissue}")
        df_t = load_and_filter(df_barc, dataset, tech, tissue)
        if df_t.empty:
            print(f"    ✗ no matching barcodes → skip")
            continue

        df_cv = add_cv_columns(df_t)
        cols  = ["barcode_clean", "slide"] + [f"fold_{i}" for i in range(1, 6)]
        out_f = out_base / f"{short_name(dataset)}--{tech}--{tissue}.csv"
        df_cv[cols].rename(columns={"barcode_clean": "barcode"}).to_csv(out_f, index=False)
        print(f"    ✓ saved {len(df_cv)} rows → {out_f}")

# ------------------------------------------------------------------#
# 4. Entrypoint
# ------------------------------------------------------------------#
if __name__ == "__main__":
    for ds in DATASETS:
        for tx in TECHS:
            process_dataset_tech(ds, tx)
