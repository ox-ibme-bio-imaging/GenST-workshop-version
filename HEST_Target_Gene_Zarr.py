#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
import zarr
from tqdm import tqdm
import multiprocessing
from multiprocessing import Pool, cpu_count

# -----------------------------
# Configuration and Paths
# -----------------------------
home_dir = './data/HEST-1k'
processed_path = './data-processed-workflow/HEST-1k'
meta_csv_path = os.path.join(home_dir, 'HEST_v1_1_0.csv')

# Load metadata (assumes columns 'st_technology', 'tissue', and 'id')
meta = pd.read_csv(meta_csv_path, sep=',', encoding='utf-8')

# Input folders for HVG and HEG counts 
hvg_input_folder = os.path.join(processed_path, 'HVG')
heg_input_folder = os.path.join(processed_path, 'HEG')

# Base output folder (final Zarr stores will be saved here)
base_output_folder = './data-training-refs-workflow/HEST-1k'

# List of tech-tissue combinations to process.
# (Tech values here are as in your gene panel filenames; adjust tissue names as needed.)
tech_tissue_list = [
    ("ST", "Brain"),
    ("ST", "Breast"),
    ("ST", "Spinal cord"),
    ("Visium", "Bowel"),
    ("Visium", "Brain"),
    ("Visium", "Skin"),
]

# -----------------------------
# Utility Functions
# -----------------------------
def load_meta_genes(meta_panel_path):
    """
    Load a gene panel from a CSV file.
    Uses column "gene" if present; otherwise, uses the first column.
    """
    df = pd.read_csv(meta_panel_path)
    if "gene" in df.columns:
        return df["gene"].tolist()
    else:
        return df.iloc[:, 0].tolist()

def get_slide_ids_by_tech_tissue(meta, tech, tissue):
    """
    Return a list of slide IDs for a given technology and tissue.
    Assumes meta has columns 'st_technology', 'tissue', and 'id'.
    For example, if tech is "ST", it is mapped to "Spatial Transcriptomics" (if needed).
    """
    # Adjust the technology label if necessary.
    if tech == "ST":
        tech_label = "Spatial Transcriptomics"
    else:
        tech_label = tech
    # Filter meta by both technology and tissue.
    return meta[(meta['st_technology'] == tech_label) & (meta['organ'] == tissue)]['id'].tolist()

# -----------------------------
# Producer Function for a Slide (Zarr version)
# -----------------------------
def process_slide_producer_zarr(slide_id, hvg_folder, heg_folder, meta_genes, queue):
    """
    For a given slide:
      1. Read the HVG CSV ({slide_id}___hvg.csv) and HEG CSV ({slide_id}___heg.csv).
      2. Combine them by taking the union of the two gene sets (preferring HVG values).
      3. Reindex the resulting DataFrame to match the meta gene panel (filling missing genes with 0).
      4. For each spot (row), create a key in the format "{slide_id}___{spot}".
      5. Push the batch (keys and expression data) to the shared queue.
    """
    hvg_file = os.path.join(hvg_folder, f"{slide_id}___hvg.csv")
    heg_file = os.path.join(heg_folder, f"{slide_id}___heg.csv")
    
    df_hvg = None
    if os.path.isfile(hvg_file):
        try:
            df_hvg = pd.read_csv(hvg_file, index_col=0)
        except Exception as e:
            print(f"[{slide_id}] Error reading {hvg_file}: {e}")
    df_heg = None
    if os.path.isfile(heg_file):
        try:
            df_heg = pd.read_csv(heg_file, index_col=0)
        except Exception as e:
            print(f"[{slide_id}] Error reading {heg_file}: {e}")
    
    if df_hvg is None and df_heg is None:
        print(f"[{slide_id}] No counts file found.")
        return
    
    if df_hvg is not None and df_heg is not None:
        combined_index = df_hvg.index.union(df_heg.index)
        df_hvg = df_hvg.reindex(index=combined_index, fill_value=0)
        df_heg = df_heg.reindex(index=combined_index, fill_value=0)
    
    if df_hvg is None:
        combined_df = df_heg.copy()
    elif df_heg is None:
        combined_df = df_hvg.copy()
    else:
        combined_df = df_hvg.copy()
        missing_genes = [gene for gene in df_heg.columns if gene not in combined_df.columns]
        if missing_genes:
            combined_df = pd.concat([combined_df, df_heg[missing_genes]], axis=1)
    
    # Reindex to match the tech-tissue specific meta gene panel.
    combined_df = combined_df.reindex(columns=meta_genes, fill_value=0)
    
    # Create keys for each spot.
    keys_batch = [f"{slide_id}___{spot}" for spot in combined_df.index]
    data_batch = combined_df.values.astype(np.float32)
    
    queue.put((keys_batch, data_batch))
    print(f"[{slide_id}] Processed {combined_df.shape[0]} spots.")

# -----------------------------
# Consumer Function for Writing Zarr
# -----------------------------
def consumer_zarr(queue, output_zarr_dir, n_genes, key_dtype='S100', chunk_size=1000):
    """
    Consumer process that:
      1. Creates a Zarr group with two extendable datasets ('data' and 'keys').
      2. Reads batches from the shared queue and appends them to the datasets.
      3. Stops when a sentinel (None) is received.
    """
    root = zarr.open_group(output_zarr_dir, mode='w')
    data_array = root.create_dataset(
        'data', shape=(0, n_genes), chunks=(chunk_size, n_genes),
        dtype='float32', compression=None, overwrite=True
    )
    keys_array = root.create_dataset(
        'keys', shape=(0,), chunks=(chunk_size,),
        dtype=key_dtype, compression=None, overwrite=True
    )
    
    current_length = 0
    pbar = tqdm(desc="Writing spots", unit="spot")
    
    while True:
        item = queue.get()
        if item is None:
            break
        keys_batch, data_batch = item
        batch_size = data_batch.shape[0]
        new_length = current_length + batch_size
        data_array.resize((new_length, n_genes))
        keys_array.resize((new_length,))
        data_array[current_length:new_length, :] = data_batch
        keys_array[current_length:new_length] = np.array(keys_batch, dtype=key_dtype)
        current_length = new_length
        pbar.update(batch_size)
    
    pbar.close()
    print(f"Zarr dataset written to {output_zarr_dir}, total spots: {current_length}")

# -----------------------------
# Processing Routine for One Tech-Tissue Cohort
# -----------------------------
def process_tech_tissue_zarr(tech, tissue, meta, hvg_folder, heg_folder, processed_path, base_output_folder, num_processes):
    print(f"\nProcessing tech-tissue cohort: {tech} - {tissue}")
    slide_ids = get_slide_ids_by_tech_tissue(meta, tech, tissue)
    print(f"[{tech} - {tissue}] Found {len(slide_ids)} slides.")
    
    # Load the tech-tissue specific gene panel.
    meta_panel_path = os.path.join(processed_path, 'gene_panels', f"shorter_meta_gene_panel_{tech}_{tissue}.csv")
    meta_genes = load_meta_genes(meta_panel_path)
    print(f"[{tech} - {tissue}] Meta gene panel has {len(meta_genes)} genes.")
    
    # Define the output Zarr directory.
    output_zarr_dir = os.path.join(base_output_folder, tech, tissue, f"HEST-combined-unified-{tech}_{tissue}.zarr")
    os.makedirs(os.path.dirname(output_zarr_dir), exist_ok=True)
    
    # Create a Manager queue for inter-process communication.
    manager = multiprocessing.Manager()
    queue = manager.Queue(maxsize=1000)
    
    # Start the consumer process.
    consumer_proc = multiprocessing.Process(
        target=consumer_zarr,
        args=(queue, output_zarr_dir, len(meta_genes))
    )
    consumer_proc.start()
    
    # Create a pool of producer processes.
    pool = Pool(processes=num_processes)
    results = []
    for slide_id in slide_ids:
        res = pool.apply_async(
            process_slide_producer_zarr,
            args=(slide_id, hvg_folder, heg_folder, meta_genes, queue)
        )
        results.append(res)
    
    for res in tqdm(results, desc="Processing slides", total=len(results)):
        res.wait()
    
    # Signal the consumer to stop.
    queue.put(None)
    pool.close()
    pool.join()
    consumer_proc.join()
    print(f"[{tech} - {tissue}] Processing complete.")

# -----------------------------
# Main Routine
# -----------------------------
def main():
    num_processes = min(cpu_count(), 4)
    print(f"Using {num_processes} processes for parallel processing.")
    
    for tech, tissue in tech_tissue_list:
        process_tech_tissue_zarr(tech, tissue, meta, hvg_input_folder, heg_input_folder, processed_path, base_output_folder, num_processes)
    
    print("All tech-tissue cohorts processed successfully.")

if __name__ == '__main__':
    main()
