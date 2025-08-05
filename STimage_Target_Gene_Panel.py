#!/usr/bin/env python3
import os
import pandas as pd
from tqdm import tqdm
import scanpy as sc

# ---------------------------
# Helper Functions (unchanged)
# ---------------------------
def check_slide_eligibility(slide_id, tech):
    coord_path = f'./data/STimage-1K4M/{tech}/coord/{slide_id}_coord.csv'
    try:
        coord = pd.read_csv(coord_path)
    except Exception as e:
        print(f"Error reading coordinate file for slide {slide_id}: {e}")
        return False
    slide_r = coord.r[0]
    if tech == "VisiumHD":
        min_r = 8
    elif tech == "Visium":
        min_r = 32
    elif tech == "ST":
        min_r = 64
    else:
        # default threshold if tech is unknown
        min_r = 32
    return slide_r > min_r

def step1_overlapping_genes(tissue_slide_dict, heg_folder):
    union_overlapping = set()
    for tissue, slide_ids in tissue_slide_dict.items():
        tissue_intersection = None
        for slide_id in slide_ids:
            csv_file = os.path.join(heg_folder, f"{slide_id}___heg_counts.csv")
            if not os.path.isfile(csv_file):
                print(f"File not found for slide {slide_id}: {csv_file}")
                continue
            try:
                df = pd.read_csv(csv_file, index_col=0)
                genes = set(df.columns)
                if tissue_intersection is None:
                    tissue_intersection = genes
                else:
                    tissue_intersection = tissue_intersection.intersection(genes)
            except Exception as e:
                print(f"Error reading {csv_file}: {e}")
        if tissue_intersection is not None:
            union_overlapping = union_overlapping.union(tissue_intersection)
    return union_overlapping

def step3_top100_genes_across_slides(heg_folder, slide_ids):
    union_top100 = set()
    for slide_id in tqdm(slide_ids, desc="HEG: Top 100 aggregated per slide"):
        csv_file = os.path.join(heg_folder, f"{slide_id}___heg_counts.csv")
        if not os.path.isfile(csv_file):
            print(f"File not found: {csv_file}")
            continue
        try:
            df = pd.read_csv(csv_file, index_col=0)
            gene_sums = df.sum(axis=0)
            top100 = gene_sums.nlargest(100).index.tolist()
            union_top100.update(top100)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    return union_top100

def process_heg_panel(tissue_slide_dict, heg_folder, output_panel_path):
    # For one cohort, get slide IDs from the single key of tissue_slide_dict.
    all_slide_ids = []
    for slides in tissue_slide_dict.values():
        all_slide_ids.extend(slides)
    
    genes_overlap = step1_overlapping_genes(tissue_slide_dict, heg_folder)
    genes_top100 = step3_top100_genes_across_slides(heg_folder, all_slide_ids)
    
    final_genes = genes_overlap.union(genes_top100)
    final_df = pd.DataFrame(sorted(final_genes), columns=["gene"])
    final_df.to_csv(output_panel_path, index=False)
    print(f"HEG gene panel saved to: {output_panel_path}")
    return output_panel_path

def step1_overlapping_genes_hvg(tissue_slide_dict, hvg_folder):
    union_overlapping = set()
    for tissue, slide_ids in tissue_slide_dict.items():
        tissue_intersection = None
        for slide_id in slide_ids:
            csv_file = os.path.join(hvg_folder, f"{slide_id}___hvg_counts.csv")
            if not os.path.isfile(csv_file):
                print(f"File not found: {csv_file}")
                continue
            try:
                df = pd.read_csv(csv_file, index_col=0)
                genes = set(df.columns)
            except Exception as e:
                print(f"Error reading {csv_file}: {e}")
                continue
            if tissue_intersection is None:
                tissue_intersection = genes
            else:
                tissue_intersection = tissue_intersection.intersection(genes)
        if tissue_intersection is not None:
            union_overlapping = union_overlapping.union(tissue_intersection)
    return union_overlapping

def step_top100_hvg_union(hvg_folder, slide_ids):
    union_top100_union = set()
    for slide_id in tqdm(slide_ids, desc="HVG: Top 100 union per slide"):
        csv_file = os.path.join(hvg_folder, f"{slide_id}___hvg_counts.csv")
        if not os.path.isfile(csv_file):
            print(f"File not found: {csv_file}")
            continue
        try:
            df = pd.read_csv(csv_file, index_col=0)
            # Method 1: Top 100 by mean expression.
            gene_means = df.mean(axis=0)
            top100_raw = set(gene_means.nlargest(100).index.tolist())
            
            # Method 2: Scanpy's highly_variable_genes.
            adata = sc.AnnData(df)
            sc.pp.highly_variable_genes(adata, n_top_genes=100)
            top100_scanpy = set(adata.var.loc[adata.var['highly_variable']].index.tolist())
            
            slide_union = top100_raw.union(top100_scanpy)
            union_top100_union.update(slide_union)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    return union_top100_union

def process_hvg_panel(tissue_slide_dict, hvg_folder, output_panel_path):
    all_slide_ids = []
    for slides in tissue_slide_dict.values():
        all_slide_ids.extend(slides)
    
    genes_overlap = step1_overlapping_genes_hvg(tissue_slide_dict, hvg_folder)
    genes_top100_union = step_top100_hvg_union(hvg_folder, all_slide_ids)
    
    final_genes = genes_overlap.union(genes_top100_union)
    final_df = pd.DataFrame(sorted(final_genes), columns=["gene"])
    final_df.to_csv(output_panel_path, index=False)
    print(f"HVG gene panel saved to: {output_panel_path}")
    return output_panel_path

def combine_gene_panels(panel_file1, panel_file2, output_file):
    df1 = pd.read_csv(panel_file1)
    df2 = pd.read_csv(panel_file2)
    genes1 = set(df1.iloc[:, 0])
    genes2 = set(df2.iloc[:, 0])
    union_genes = genes1.union(genes2)
    union_df = pd.DataFrame(sorted(union_genes), columns=["gene"])
    union_df.to_csv(output_file, index=False)
    print(f"Combined gene panel saved to: {output_file}")
    print(f"Number of genes in the combined panel: {len(union_genes)}")
    return output_file

# ---------------------------
# Processing Each Tech–Tissue Cohort
# ---------------------------
def process_cohorts():
    # Base folders (update these paths as needed)
    base_processed_dir = "./data-processed-workflow/STimage-1K4M"
    gene_panel_dir = os.path.join(base_processed_dir, "gene_panels")
    os.makedirs(gene_panel_dir, exist_ok=True)
    heg_folder = os.path.join(base_processed_dir, "HEG")
    hvg_folder = os.path.join(base_processed_dir, "HVG")
    
    # Read metadata CSV containing columns: slide_id, tech, tissue_type.
    metadata_file = "./barcodes-workflow/STimage--cohorts_with_more_than_50_slides.csv"  # Update with the correct path if needed.
    df_meta = pd.read_csv(metadata_file)
    
    # Loop through each unique combination of tech and tissue type.
    for tech in df_meta["tech"].unique():
        df_tech = df_meta[df_meta["tech"] == tech]
        for tissue in df_tech["tissue_type"].unique():
            # Filter for the current cohort.
            cohort_df = df_tech[df_tech["tissue_type"] == tissue]
            slide_ids = cohort_df["slide_id"].tolist()
            # Apply slide eligibility check.
            slide_ids = [sid for sid in slide_ids if check_slide_eligibility(sid, tech)]
            if not slide_ids:
                print(f"No eligible slides for cohort {tech} - {tissue}")
                continue
            
            print(f"\nProcessing cohort: Tech: {tech}, Tissue: {tissue} with {len(slide_ids)} eligible slides")
            # Create a dictionary expected by the panel processing functions.
            tissue_slide_dict = {tissue: slide_ids}
            
            # Define output file names that include tech and tissue type.
            heg_output = os.path.join(gene_panel_dir, f"shorter_meta_gene_panel_{tech}_{tissue}_heg.csv")
            hvg_output = os.path.join(gene_panel_dir, f"shorter_meta_gene_panel_{tech}_{tissue}_hvg.csv")
            union_output = os.path.join(gene_panel_dir, f"shorter_meta_gene_panel_{tech}_{tissue}.csv")
            
            # Process HEG and HVG panels then combine them.
            process_heg_panel(tissue_slide_dict, heg_folder, heg_output)
            process_hvg_panel(tissue_slide_dict, hvg_folder, hvg_output)
            combine_gene_panels(heg_output, hvg_output, union_output)

if __name__ == "__main__":
    process_cohorts()
