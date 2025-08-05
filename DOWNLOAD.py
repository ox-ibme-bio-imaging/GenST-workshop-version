import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download, login, HfApi
import pandas as pd
import datasets

# ==== CONFIGURATION ====
# Set directory paths and repo ids here for easy editing
DOWNLOAD_DIR = "./data/STimage-1K4M"
HEST_LOCAL_DIR = "./data/HEST-1k"
HEST_CSV_PATH = "./data/HEST_v1_1_0.csv"
STIMAGE_REPO_ID = "jiawennnn/STimage-1K4M"
HEST_REPO_ID = "MahmoodLab/hest"

# ==== ENVIRONMENT SETUP ====
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN not found in environment variables (.env file missing or misconfigured).")

# ==== HUGGINGFACE LOGIN ====
login(token=HF_TOKEN)

# ==== DATASET DOWNLOAD FUNCTIONS ====
def download_hf_dataset(repo_id: str, download_dir: str):
    """Download a dataset from HuggingFace Hub to a specified directory."""
    os.makedirs(download_dir, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=download_dir,
        local_dir_use_symlinks=False
    )
    print(f"Files for '{repo_id}' downloaded to: {download_dir}")

def get_dataset_size(repo_id: str):
    """Print file sizes and total size for a dataset hosted on HuggingFace Hub."""
    api = HfApi()
    dataset_info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    total_size_bytes = 0
    print(f"File sizes for dataset '{repo_id}':\n")
    for file in dataset_info.siblings:
        filename = file.rfilename
        size_in_bytes = file.size or 0
        total_size_bytes += size_in_bytes
        size_mb = size_in_bytes / (1024 * 1024)
        print(f"  {filename}: {size_mb:.2f} MB")
    total_size_mb = total_size_bytes / (1024 * 1024)
    print(f"\nTotal size: {total_size_mb:.2f} MB\n")

# ==== DATA PROCESSING FUNCTIONS ====
def get_visium_ids_from_csv(csv_path: str):
    """Load a CSV and return a list of 'id's where st_technology == 'Visium'."""
    df = pd.read_csv(csv_path)
    visium_entries = df[df['st_technology'] == 'Visium']
    visium_ids = visium_entries['id'].tolist()
    print(f"Visium IDs: {visium_ids}")
    return visium_ids

def load_large_hf_dataset(repo_id: str, local_dir: str):
    """
    Download and cache a large HuggingFace dataset.
    WARNING: This may use significant disk space (HEST is ~1TB).
    """
    print(f"Loading dataset '{repo_id}' (this may take a while and requires ~1TB disk space!)")
    dataset = datasets.load_dataset(
        repo_id,
        cache_dir=local_dir,
        patterns='*'
    )
    print("Dataset loaded.")
    return dataset

# ==== EXAMPLE USAGE ====

# 1. Download STimage-1K4M dataset
download_hf_dataset(STIMAGE_REPO_ID, DOWNLOAD_DIR)

# 2. Get file sizes for HEST
get_dataset_size(HEST_REPO_ID)

# 3. Get Visium IDs from HEST CSV
visium_ids = get_visium_ids_from_csv(HEST_CSV_PATH)
