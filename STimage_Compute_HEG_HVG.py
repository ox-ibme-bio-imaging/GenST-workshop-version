#!/usr/bin/env python3
"""
Optimised workflow for HVG/HEG extraction
* Memory‑friendly (CSR sparse matrices, float32)
* CPU‑friendly   (joblib + all available cores)
* Clean logging + tqdm progress bar
"""

import os
from pathlib import Path
import logging
import pandas as pd
import numpy as np
import scanpy as sc
from scipy import sparse
from joblib import Parallel, delayed
from tqdm import tqdm

# ---------------------------------------------------------------------#
# 1 . Configuration
# ---------------------------------------------------------------------#
home_dir      = Path("./data/STimage-1K4M")
processed_dir = Path("./data-processed-workflow/STimage-1K4M")
hvg_dir       = processed_dir / "HVG"
heg_dir       = processed_dir / "HEG"
num_cpu       = 8

for d in (hvg_dir, heg_dir):
    d.mkdir(parents=True, exist_ok=True)

meta_file = home_dir / "meta" / "meta_all_gene02122025.csv"
meta      = pd.read_csv(meta_file, sep=",", encoding="utf-8")

# ­Logging
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------#
# 2 . Per‑slide worker
# ---------------------------------------------------------------------#
def process_slide(row) -> str:
    slide = row.slide
    tech  = row.tech
    hvg_f = hvg_dir / f"{slide}___hvg_counts.csv"
    heg_f = heg_dir / f"{slide}___heg_counts.csv"

    if hvg_f.exists() and heg_f.exists():
        log.info("Skipping %s (already done)", slide)
        return slide

    try:
        # ---- I/O ----
        gene_exp_file = home_dir / tech / "gene_exp" / f"{slide}_count.csv"
        df            = pd.read_csv(gene_exp_file, index_col=0)
        df_numeric    = df.apply(pd.to_numeric, errors='coerce')  # converts non-numeric to NaN
        df_numeric    = df_numeric.dropna(axis=1, how='any')      # drop columns with any NaN
        X             = sparse.csr_matrix(df_numeric.values.astype(np.float32))          # ↓ RAM

        # ---- AnnData ----
        adata = sc.AnnData(
            X,
            obs=pd.DataFrame(index=df.index),
            var=pd.DataFrame(index=df.columns),
        )
        adata.var_names_make_unique()

        # ---- Pre‑processing (UNCHANGED parameters) ----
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
# 3 . Parallel execution
# ---------------------------------------------------------------------#
n_jobs = num_cpu     # use every physical core

Parallel(n_jobs=n_jobs, backend="loky")(
    delayed(process_slide)(row)
    for row in tqdm(
        meta.itertuples(index=False), 
        total=len(meta), 
        desc="Processing slides",
        unit="slide",
    )
)