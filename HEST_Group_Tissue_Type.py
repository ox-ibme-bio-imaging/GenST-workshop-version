import os
import pandas as pd

meta = pd.read_csv('./data/HEST-1k/HEST_v1_1_0.csv', sep=',', encoding='utf-8')
st_slides = meta[meta['st_technology'] == 'Spatial Transcriptomics']

output_base = "./data-training-refs-workflow"

# Group by 'organ' and save the list of 'id's for each organ type into separate text files
output_dir = f'{output_base}/HEST-1k/ST'
os.makedirs(output_dir, exist_ok=True)

for organ, group in st_slides.groupby('organ'):
    organ_ids = group['id'].tolist()
    if organ == 'Lung/Brain': organ = 'Lung'
    if organ == 'Kidney/Brain': organ = 'Kidney'
    file_path = os.path.join(output_dir, f"{organ}_slides.txt")
    with open(file_path, 'w') as f:
        for slide_id in organ_ids:
            f.write(f"{slide_id}\n")

print("Files saved successfully.")

meta = pd.read_csv('./data/HEST-1k/HEST_v1_1_0.csv', sep=',', encoding='utf-8')
st_slides = meta[meta['st_technology'] == 'Visium']

# Group by 'organ' and save the list of 'id's for each organ type into separate text files
output_dir = f'{output_base}/HEST-1k/Visium'
os.makedirs(output_dir, exist_ok=True)

for organ, group in st_slides.groupby('organ'):
    organ_ids = group['id'].tolist()
    if organ == 'Lung/Brain': organ = 'Lung'
    if organ == 'Kidney/Brain': organ = 'Kidney'
    file_path = os.path.join(output_dir, f"{organ}_slides.txt")
    with open(file_path, 'w') as f:
        for slide_id in organ_ids:
            f.write(f"{slide_id}\n")

print("Files saved successfully.")

# Define the base path
base_path = "./data-training-refs-workflow/HEST-1k"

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
output_df.to_csv('./barcodes-workflow/HEST--cohorts_with_more_than_50_slides.csv', index=False)