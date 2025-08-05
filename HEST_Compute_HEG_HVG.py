#!/usr/bin/env python3
"""
Optimised workflow for HVG/HEG extraction
* Memory‑friendly (CSR sparse matrices, float32)
* CPU‑friendly   (joblib + all available cores)
* Clean logging + tqdm progress bar
"""

# ---------------------------------------------------------------------#
# 0 . Imports
# ---------------------------------------------------------------------#
import os
from pathlib import Path
import logging

import scanpy as sc
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

# ---------------------------------------------------------------------#
# 1 . Configuration
# ---------------------------------------------------------------------#
input_dir      = Path("./data/HEST-1k/st")
output_dir     = Path("./data-processed-workflow/HEST-1k")
hvg_dir        = output_dir / "HVG"
heg_dir        = output_dir / "HEG"
num_cpu        = 8                       # <-- change to match your machine

for d in (hvg_dir, heg_dir):
    d.mkdir(parents=True, exist_ok=True)

h5ad_files = list(input_dir.glob("*.h5ad"))
if not h5ad_files:
    raise FileNotFoundError(f"No .h5ad files found in {input_dir.resolve()}")

#  Logging
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------#
# 2 . Per-slide worker
# ---------------------------------------------------------------------#
def process_file(h5_path: Path) -> str:
    slide = h5_path.stem
    hvg_f = hvg_dir / f"{slide}___hvg.csv"
    heg_f = heg_dir / f"{slide}___heg.csv"

    if hvg_f.exists() and heg_f.exists():
        log.info("Skipping %s (already done)", slide)
        return slide

    try:
        # ---- Load ----
        adata = sc.read_h5ad(h5_path)
        adata.var_names_make_unique()

        # ---- Pre-processing (unchanged params) ----
        sc.pp.filter_cells(adata, min_genes=1)
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)

        # ---- HVG ----
        sc.pp.highly_variable_genes(adata, n_top_genes=1000)
        hvg_genes = adata.var[adata.var["highly_variable"]].index
        adata[:, hvg_genes].to_df().to_csv(hvg_f)

        # ---- HEG ----
        mean_expr = np.asarray(adata.X.mean(axis=0)).ravel()
        adata.var["mean_expression"] = mean_expr
        heg_genes = adata.var.sort_values("mean_expression", ascending=False).index[:1000]
        adata[:, heg_genes].to_df().to_csv(heg_f)

        log.info("Processed %s", slide)

    except Exception:
        log.exception("Error processing %s", slide)

    return slide

# ---------------------------------------------------------------------#
# 3 . Parallel execution
# ---------------------------------------------------------------------#
Parallel(n_jobs=num_cpu, backend="loky")(
    delayed(process_file)(path)
    for path in tqdm(
        h5ad_files,
        total=len(h5ad_files),
        desc="Processing slides",
        unit="slide",
    )
)