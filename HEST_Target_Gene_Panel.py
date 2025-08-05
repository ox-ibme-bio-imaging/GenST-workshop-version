#!/usr/bin/env python3
import os
import pandas as pd
import scanpy as sc
from tqdm import tqdm

# ---------------------------
# HEG Processing Functions
# ---------------------------
def step1_overlapping_genes(tissue_slide_dict, heg_folder):
    """
    For each tissue type in tissue_slide_dict, load the HEG counts CSV for each slide and compute the intersection
    of gene names (columns). Then take the union of these intersections across tissues.
    """
    union_overlapping = set()
    for tissue, slide_ids in tissue_slide_dict.items():
        tissue_intersection = None
        for slide_id in slide_ids:
            csv_file = os.path.join(heg_folder, f"{slide_id}___heg.csv")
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
    """
    For each slide, load the HEG counts CSV, aggregate gene counts across spots,
    and select the top 100 expressed genes. Then compute the union over all slides.
    """
    union_top100 = set()
    for slide_id in tqdm(slide_ids, desc="HEG: Top 100 aggregated per slide"):
        csv_file = os.path.join(heg_folder, f"{slide_id}___heg.csv")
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
    """
    Process HEG counts to create a gene panel by computing the union of:
      1. Overlapping genes across tissue types.
      2. Top 100 expressed genes per slide (aggregating spots).
    The final gene set is saved as a CSV.
    """
    # For a single cohort we get slide IDs from the only tissue in the dict.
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

# ---------------------------
# HVG Processing Functions
# ---------------------------
def step1_overlapping_genes_hvg(tissue_slide_dict, hvg_folder):
    """
    For each tissue type in tissue_slide_dict, load the HVG counts CSV for each slide and compute the intersection
    of gene names. Then take the union of these intersections across tissues.
    """
    union_overlapping = set()
    for tissue, slide_ids in tissue_slide_dict.items():
        tissue_intersection = None
        for slide_id in slide_ids:
            csv_file = os.path.join(hvg_folder, f"{slide_id}___hvg.csv")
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

def step2_top100_union_genes_hvg(hvg_folder, slide_ids):
    """
    For each slide, load the HVG CSV, compute the top 100 genes by mean expression and
    top 100 genes as identified by Scanpy's highly_variable_genes. 
    Then take the union of these two sets for the slide and return the union across slides.
    """
    union_top100_union = set()
    for slide_id in tqdm(slide_ids, desc="HVG: Top 100 union per slide"):
        csv_file = os.path.join(hvg_folder, f"{slide_id}___hvg.csv")
        if not os.path.isfile(csv_file):
            print(f"File not found: {csv_file}")
            continue
        try:
            df = pd.read_csv(csv_file, index_col=0)
            # Method 1: Top 100 by mean expression.
            gene_means = df.mean(axis=0)
            top100_raw = set(gene_means.nlargest(100).index.tolist())
            
            # Method 2: Top 100 by Scanpy's highly_variable_genes.
            adata = sc.AnnData(df)
            sc.pp.highly_variable_genes(adata, n_top_genes=100)
            top100_scanpy = set(adata.var.loc[adata.var['highly_variable']].index.tolist())
            
            # Union for this slide.
            slide_union = top100_raw.union(top100_scanpy)
            union_top100_union.update(slide_union)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    return union_top100_union

def process_hvg_panel(tissue_slide_dict, hvg_folder, output_panel_path):
    """
    Process HVG counts to create a gene panel by computing the union of:
      1. Overlapping genes across tissue types.
      2. HVG genes per slide as the union of:
           - Top 100 genes by mean expression.
           - Top 100 genes from Scanpy's highly_variable_genes.
    The final gene set is saved as a CSV.
    """
    # For a single cohort we get slide IDs from the only tissue in the dict.
    all_slide_ids = []
    for slides in tissue_slide_dict.values():
        all_slide_ids.extend(slides)
    
    genes_overlap = step1_overlapping_genes_hvg(tissue_slide_dict, hvg_folder)
    genes_top100_union = step2_top100_union_genes_hvg(hvg_folder, all_slide_ids)
    
    final_genes = genes_overlap.union(genes_top100_union)
    final_df = pd.DataFrame(sorted(final_genes), columns=["gene"])
    final_df.to_csv(output_panel_path, index=False)
    print(f"HVG gene panel saved to: {output_panel_path}")
    return output_panel_path

# ---------------------------
# Function to Combine Gene Panels
# ---------------------------
def combine_gene_panels(panel_file1, panel_file2, output_file):
    """
    Load two gene panel CSV files, take the union of their genes, and save
    the combined gene panel to a new CSV.
    """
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
# Main Routine for Tech-Tissue Cohorts
# ---------------------------
def main():
    # Path to the CSV mapping file.
    mapping_csv = "./barcodes-workflow/HEST--cohorts_with_more_than_50_slides.csv"  # Update this path accordingly
    df = pd.read_csv(mapping_csv)
    # The CSV should contain columns: slide_id, tech, tissue_type
    # Group by technology and tissue type.
    groups = df.groupby(["tech", "tissue_type"])
    
    # Define base directories (adjust these paths as needed)
    base_processed_dir = "./data-processed-workflow/HEST-1k"
    gene_panel_dir = os.path.join(base_processed_dir, "gene_panels")
    heg_folder = os.path.join(base_processed_dir, "HEG")
    hvg_folder = os.path.join(base_processed_dir, "HVG")
    os.makedirs(gene_panel_dir, exist_ok=True)
    
    # Process each (tech, tissue) cohort separately.
    for (tech, tissue), group in groups:
        slide_ids = group["slide_id"].unique().tolist()
        # Create a dictionary with the tissue type as key (even though it's just one) and list of slide IDs as value.
        tissue_slide_dict = {tissue: slide_ids}
        
        # Define output file names with descriptive names.
        heg_output = os.path.join(gene_panel_dir, f"shorter_meta_gene_panel_{tech}_{tissue}_heg.csv")
        hvg_output = os.path.join(gene_panel_dir, f"shorter_meta_gene_panel_{tech}_{tissue}_hvg.csv")
        union_output = os.path.join(gene_panel_dir, f"shorter_meta_gene_panel_{tech}_{tissue}.csv")
        
        print(f"\nProcessing cohort: Tech = {tech}, Tissue = {tissue} ({len(slide_ids)} slides)")
        process_heg_panel(tissue_slide_dict, heg_folder, heg_output)
        process_hvg_panel(tissue_slide_dict, hvg_folder, hvg_output)
        combine_gene_panels(heg_output, hvg_output, union_output)

if __name__ == "__main__":
    main()
