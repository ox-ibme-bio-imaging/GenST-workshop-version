from pathlib import Path
import pandas as pd
import os

# ------------------------------------------------------------------#
# 1.  Paths & I/O
# ------------------------------------------------------------------#
META_CSV       = Path("./data/STimage-1K4M/meta/meta_all_gene02122025.csv")
OUTPUT_TOP_DIR = Path("./data-training-refs-workflow/STimage-1K4M")
PROCESSED_DIR  = Path("./data-processed-workflow/STimage-1K4M")   # (unused here)

# ------------------------------------------------------------------#
# 2.  Tissue-mapping utilities
# ------------------------------------------------------------------#
RAW_TISSUES = [
    'arm', 'b16f10 syngeneic tumor', 'bone', 'brain', 'brain+kidney', 'brain+lung',
    'breast', 'cerebellum', 'cervix', 'colon', 'colorectal', 'digit', 'embryo',
    'endometrium', 'gastrocnemius', 'glioblastoma', 'glioma', 'heart', 'joint',
    'kidney', 'lacrimal gland', 'largeintestine', 'leiomyosarcoma', 'liver',
    'lung', 'lymph node', 'lymphnode', 'melanoma', 'mouse colon and human skin',
    'mouse duodenum and human skin', 'mouse heart and human skin', 'mouth', 'muscle',
    'olfactory bulb', 'olfactory epithelium', 'ovary', 'pancreas', 'prostate',
    'root', 'skin', 'spleen', 'stomach', 'tail', 'tendon', 'the main electric organ',
    'thymus', 'tissue specimen', 'undifferentiated pleomorphic sarcoma', 'xenograft'
]

TISSUE_MAPPING = {
    'skin': ['skin', 'mouse duodenum and human skin', 'mouse heart and human skin',
             'melanoma', 'b16f10 syngeneic tumor'],
    'breast': ['breast'],
    'heart': ['heart', 'mouse heart and human skin'],
    'brain': ['brain', 'cerebellum', 'glioblastoma', 'glioma', 'olfactory bulb',
              'olfactory epithelium'],
    'embryo': ['embryo'],
    'colon': ['colon', 'colorectal', 'largeintestine', 'mouse colon and human skin',
              'intestine'],
    'kidney': ['kidney', 'brain+kidney'],
    'lung'  : ['lung', 'brain+lung'],
    'stomach': ['stomach'],
    'ovary': ['ovary'],
    'liver': ['liver'],
    'lymph node': ['lymph node', 'lymphnode'],
    'pancreas': ['pancreas'],
    'muscle': ['muscle', 'gastrocnemius'],
    'spleen': ['spleen'],
    'endometrium': ['endometrium'],
    'thymus': ['thymus'],
    'bone': ['bone', 'joint'],
    'mouth': ['mouth'],
    'lacrimal gland': ['lacrimal gland'],
    'soft tissue': ['tendon', 'tissue specimen', 'arm', 'tail', 'digit',
                    'undifferentiated pleomorphic sarcoma', 'leiomyosarcoma'],
    'prostate': ['prostate'],
    'cervix': ['cervix'],
    # miscellaneous
    'unknown': ['the main electric organ', 'root', 'xenograft']
}

# Build reverse look-up once
REVERSE_MAP = {
    alias.lower(): broad for broad, aliases in TISSUE_MAPPING.items() for alias in aliases
}

def map_tissue(raw: str) -> str:
    """Map fine-grained tissue name to broad category; unknown if not matched."""
    return REVERSE_MAP.get(raw.strip().lower(), 'unknown')

# ------------------------------------------------------------------#
# 3.  Core grouping / writing function
# ------------------------------------------------------------------#
def write_slide_lists(df: pd.DataFrame, tech: str) -> None:
    """
    For one technology ("ST" or "Visium"):
      * group slides by broad tissue
      * write each list to OUTPUT_TOP_DIR / <tech> / <broad>_slides.txt
    """
    tech_df = df[df['tech'] == tech].copy()
    tech_df['broad_tissue'] = tech_df['tissue'].apply(map_tissue)

    out_dir = OUTPUT_TOP_DIR / tech
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = tech_df.groupby('broad_tissue')['slide']
    for broad, slides in grouped:
        path = out_dir / f"{broad}_slides.txt"
        path.write_text("\n".join(slides))
        print(f"[{tech}] {broad:<15}  {len(slides):>3} slides ➜ {path}")

# ------------------------------------------------------------------#
# 4.  Run
# ------------------------------------------------------------------#
meta = pd.read_csv(META_CSV)

write_slide_lists(meta, tech="ST")
write_slide_lists(meta, tech="Visium")

# Define the base path
base_path = "./data-training-refs-workflow/STimage-1K4M"

# Initialize a list to store the results
results = []

# Iterate through the directories for each technology and tissue type
for tech in os.listdir(base_path):
    tech_path = os.path.join(base_path, tech)
    if os.path.isdir(tech_path):
        for tissue_file in os.listdir(tech_path):
            if tissue_file.endswith("_slides.txt"):
                tissue_type = tissue_file.replace("_slides.txt", "")
                file_path = os.path.join(tech_path, tissue_file)
                
                # Read the slide IDs from the file
                with open(file_path, "r") as f:
                    slide_ids = f.read().splitlines()
                
                # Check if the number of slides is greater than 50
                if len(slide_ids) > 50:
                    for slide_id in slide_ids:
                        results.append({"slide_id": slide_id, "tech": tech, "tissue_type": tissue_type})

# Save the results to a CSV file
output_df = pd.DataFrame(results)
os.makedirs('./barcodes-workflow', exist_ok=True)
output_df.to_csv('./barcodes-workflow/STimage--cohorts_with_more_than_50_slides.csv', index=False)
