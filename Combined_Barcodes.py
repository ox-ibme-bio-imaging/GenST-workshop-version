#!/usr/bin/env python3
"""
Concatenate “keys” coming from all tissue-level *.zarr* folders into one
dataset-wide, tech-specific Zarr store.

Directory layout expected
ROOT/
 ├─ STimage-1K4M/
 │   ├─ ST/
 │   │   ├─ brain/   └─ …/tissueN/
 │   │        └─ something.zarr/               (must contain an array called "keys")
 │   └─ Visium/
 │        └─ …
 └─ HEST-1k/
      └─ ST/ or Visium/  → tissue/ → *.zarr/
      
Result
ROOT/STimage-1K4M/ST/STimage-combined-unified-ST.zarr/
 ├─ keys     : 1-D array of dtype S100, chunked (1000,)
 └─ data     : 1-D int8 zeros, same length
(similarly for every <dataset>/<tech>)
"""

from pathlib import Path
import zarr
import numpy as np

ROOT = Path("./data-training-refs-workflow")                     # <-- change if needed
DATASETS = ["HEST-1k", "STimage-1K4M"]
TECHS     = ["ST", "Visium"]
KEY_DTYPE = "S100"
CHUNK     = 1000

def collect_keys(tissue_zarr: Path) -> np.ndarray:
    """Read 1-D array <keys> from a tissue-level Zarr store."""
    try:
        return zarr.open(tissue_zarr, mode="r")["keys"][:]
    except Exception as e:
        raise RuntimeError(f"Cannot read keys in {tissue_zarr}: {e}")

def combine_one(dataset: str, tech: str) -> None:
    tech_dir = ROOT / dataset / tech
    if not tech_dir.exists():
        print(f"[skip] {tech_dir} not present")
        return

    all_keys = []
    for tissue_dir in filter(Path.is_dir, tech_dir.iterdir()):
        zarr_paths = list(tissue_dir.glob("*.zarr"))
        if not zarr_paths:
            continue  # ignore empty tissues
        # assume single zarr per tissue
        all_keys.append(collect_keys(zarr_paths[0]))

    if not all_keys:
        print(f"[skip] no tissue keys found in {tech_dir}")
        return

    concat_keys = np.concatenate(all_keys)

    out_store = tech_dir / f"{dataset.split('-')[0]}-combined-unified-{tech}.zarr"
    if out_store.exists():
        out_store.unlink(missing_ok=True)          # overwrite

    root = zarr.open(out_store, mode="w")
    root.array(
        name="keys",
        data=concat_keys,
        dtype=KEY_DTYPE,
        chunks=(CHUNK,),
        overwrite=True,
    )
    root.zeros(
        name="data",
        shape=(len(concat_keys),),
        dtype="int8",
        chunks=(CHUNK,),
        overwrite=True,
    )
    print(f"[OK] {out_store} written  ({len(concat_keys)} keys)")

def main():
    for ds in DATASETS:
        for tech in TECHS:
            combine_one(ds, tech)

if __name__ == "__main__":
    main()
