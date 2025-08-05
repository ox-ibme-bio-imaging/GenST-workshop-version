#!/usr/bin/env python3
import os
import math
import pandas as pd
import numpy as np
import zarr
from tqdm import tqdm
import multiprocessing

# -------------------------------------
# Utility functions
# -------------------------------------
def load_meta_genes(meta_panel_path):
    """
    Load a gene panel from a CSV file.
    If a header is present (e.g. column "gene"), that column is used.
    Otherwise, the first column is assumed to contain the gene names.
    """
    meta_df = pd.read_csv(meta_panel_path)
    if "gene" in meta_df.columns:
        return meta_df["gene"].tolist()
    else:
        return meta_df.iloc[:, 0].tolist()

def get_slide_ids_by_tech_tissue(meta_df, tech, tissue):
    """
    Return a list of slide IDs for a given technology and tissue type from the meta DataFrame.
    This function assumes that meta_df has columns 'tech' and 'tissue'.
    """
    sub_df = meta_df[(meta_df['tech'] == tech) & (meta_df['tissue'] == tissue)]
    return sub_df['slide'].tolist()

# -------------------------------------
# Producer function for a single slide (Zarr version)
# -------------------------------------
def process_slide_producer_zarr(slide_id, hvg_folder, heg_folder, meta_genes, queue):
    """
    Process a single slide by:
      1. Reading the HVG and HEG counts CSV files.
      2. Combining them by taking the union of the gene sets (preferring HVG values).
      3. Reindexing the result to match the meta gene panel (missing genes filled with 0).
      4. Accumulating all spot keys and the expression data (as a batch).
      5. Pushing the (keys_batch, data_batch) tuple into the shared queue.
    """
    hvg_file = os.path.join(hvg_folder, f"{slide_id}___hvg_counts.csv")
    heg_file = os.path.join(heg_folder, f"{slide_id}___heg_counts.csv")
    
    # Load HVG counts if available
    df_hvg = None
    if os.path.isfile(hvg_file):
        try:
            df_hvg = pd.read_csv(hvg_file, index_col=0)
        except Exception as e:
            print(f"Error reading {hvg_file}: {e}")
    # Load HEG counts if available
    df_heg = None
    if os.path.isfile(heg_file):
        try:
            df_heg = pd.read_csv(heg_file, index_col=0)
        except Exception as e:
            print(f"Error reading {heg_file}: {e}")
    
    # If neither file exists, skip this slide.
    if df_hvg is None and df_heg is None:
        print(f"No counts file found for slide {slide_id}")
        return
    
    # If only one is available, use it.
    if df_hvg is None:
        combined_df = df_heg.copy()
    elif df_heg is None:
        combined_df = df_hvg.copy()
    else:
        # Both files exist: start with HVG and add missing genes from HEG.
        combined_df = df_hvg.copy()
        missing_genes = [gene for gene in df_heg.columns if gene not in combined_df.columns]
        if missing_genes:
            combined_df = pd.concat([combined_df, df_heg[missing_genes]], axis=1)
    
    # If indices (spots) differ between files, take the union.
    if df_hvg is not None and df_heg is not None:
        combined_index = df_hvg.index.union(df_heg.index)
        combined_df = combined_df.reindex(index=combined_index, fill_value=0)
    
    # Reindex columns to match the meta gene panel (fill missing genes with 0).
    combined_df = combined_df.reindex(columns=meta_genes, fill_value=0)
    
    # Accumulate all spot keys and data for this slide.
    keys_batch = combined_df.index.tolist()
    data_batch = combined_df.values.astype(np.float32)  # shape: (num_spots, n_genes)
    
    # Push the batch into the queue.
    queue.put((keys_batch, data_batch))
    
    print(f"Slide {slide_id} processed, {combined_df.shape[0]} spots enqueued.")

# -------------------------------------
# Consumer function for writing Zarr datasets
# -------------------------------------
def consumer_zarr(queue, output_zarr_dir, n_genes, key_dtype='S256', chunk_size=1000):
    """
    Consumer process that:
      1. Creates a Zarr group with two extendable datasets:
         - 'data': a 2D array of shape (0, n_genes) for gene expression data.
         - 'keys': a 1D array of shape (0,) for spot keys.
      2. Reads slide batches from the queue and appends each batch to the datasets.
      3. Updates a tqdm progress bar with the number of spots written.
      4. Stops when a sentinel value (None) is received.
    """
    # Open (or create) the Zarr group.
    root = zarr.open_group(output_zarr_dir, mode='w')
    # Create extendable datasets.
    data_array = root.create_dataset(
        'data', shape=(0, n_genes), chunks=(chunk_size, n_genes),
        dtype='float32', compression=None, overwrite=True
    )
    keys_array = root.create_dataset(
        'keys', shape=(0,), chunks=(chunk_size,),
        dtype=key_dtype, compression=None, overwrite=True
    )
    
    current_length = 0  # Track current length of datasets.
    pbar = tqdm(desc="Writing spots", unit="spot")
    
    while True:
        item = queue.get()
        if item is None:  # Sentinel to signal termination.
            break
        keys_batch, data_batch = item
        batch_size = data_batch.shape[0]
        new_length = current_length + batch_size
        # Resize datasets to accommodate the new batch.
        data_array.resize((new_length, n_genes))
        keys_array.resize((new_length,))
        # Append the batch.
        data_array[current_length:new_length, :] = data_batch
        keys_array[current_length:new_length] = np.array(keys_batch, dtype=key_dtype)
        current_length = new_length
        pbar.update(batch_size)
    
    pbar.close()
    print(f"Zarr dataset written to {output_zarr_dir}, total spots: {current_length}")

# -------------------------------------
# Function to process all slides for a tech-tissue cohort (Zarr version)
# -------------------------------------
def process_unification_for_tech_tissue_zarr(meta_df, tech, tissue, hvg_folder, heg_folder, output_zarr_dir, meta_panel_path, ncpus=4):
    """
    For a given technology-tissue combination:
      - Loads the tech-tissue specific meta gene panel.
      - Retrieves the slide IDs for the combination.
      - Launches producer processes that accumulate slide batches.
      - Uses a consumer process to write batches into extendable Zarr datasets.
    """
    meta_genes = load_meta_genes(meta_panel_path)
    print(f"[{tech} - {tissue}] {len(meta_genes)} genes loaded from: {meta_panel_path}")
    slide_ids = get_slide_ids_by_tech_tissue(meta_df, tech, tissue)
    print(f"[{tech} - {tissue}] {len(slide_ids)} slides to process.")
    
    # Create a Manager queue for inter-process communication.
    manager = multiprocessing.Manager()
    queue = manager.Queue(maxsize=100)
    
    # Start the consumer process.
    consumer_proc = multiprocessing.Process(
        target=consumer_zarr,
        args=(queue, output_zarr_dir, len(meta_genes))
    )
    consumer_proc.start()
    
    # Create a pool of producer processes.
    pool = multiprocessing.Pool(processes=ncpus)
    results = []
    for slide_id in slide_ids:
        res = pool.apply_async(
            process_slide_producer_zarr,
            args=(slide_id, hvg_folder, heg_folder, meta_genes, queue)
        )
        results.append(res)
    
    # Wait for all producer tasks to complete.
    for res in tqdm(results, desc="Processing slides", total=len(results)):
        res.wait()
    
    # Signal consumer termination.
    queue.put(None)
    
    # Clean up the pool and wait for the consumer.
    pool.close()
    pool.join()
    consumer_proc.join()

# -------------------------------------
# Main processing routine
# -------------------------------------
def main():
    # Define base directories.
    home_dir = './data/STimage-1K4M'
    meta_df_path = os.path.join(home_dir, 'meta', 'meta_all_gene02122025.csv')
    meta_df = pd.read_csv(meta_df_path, sep=',', encoding='utf-8')
    
    base_input_folder = "./data-processed-workflow/STimage-1K4M"
    base_output_folder = "./data-training-refs-workflow/STimage-1K4M"
    
    # Directory containing the tech-tissue gene panel CSVs.
    gene_panel_dir = os.path.join(base_input_folder, "gene_panels")
    
    # List of technology-tissue combinations to process.
    tech_tissue_list = [
       ("ST", "breast"),
       ("Visium", "breast"),
       ("Visium", "brain"),
       ("Visium", "heart"),
    ]
    
    hvg_folder = os.path.join(base_input_folder, "HVG")
    heg_folder = os.path.join(base_input_folder, "HEG")
    
    for tech, tissue in tech_tissue_list:
        # Construct the gene panel file path for this tech-tissue.
        meta_panel_filename = f"shorter_meta_gene_panel_{tech}_{tissue}.csv"
        meta_panel_path = os.path.join(gene_panel_dir, meta_panel_filename)
        
        # Define the output Zarr directory for this cohort.
        output_zarr_dir = os.path.join(
            base_output_folder,
            tech,
            tissue,
            f"STimage-combined-unified-{tech}_{tissue}.zarr"
        )
        
        print(f"\nProcessing {tech} - {tissue} and writing to Zarr...")
        process_unification_for_tech_tissue_zarr(
            meta_df, tech, tissue, hvg_folder, heg_folder,
            output_zarr_dir, meta_panel_path, ncpus=4
        )

if __name__ == "__main__":
    main()
