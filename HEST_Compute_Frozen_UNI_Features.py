import os
import numpy as np
import torch
from torchvision import transforms
import timm
from huggingface_hub import login  # , hf_hub_download
from PIL import Image
import h5py
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from glob import glob
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get the value of HF_TOKEN
HF_TOKEN = os.getenv("HF_TOKEN")

print(f"HF_TOKEN: {HF_TOKEN}")


def initialize_model(local_dir="./pathology-foundation-model-weights/vit_large_patch16_224.dinov2.uni_mass100k/"):
    """
    Log in to Hugging Face, load the model, and set it to evaluation mode.
    """
    # Log in using your Hugging Face User Access Token.
    login(HF_TOKEN)

    os.makedirs(local_dir, exist_ok=True)
    
    # Optionally, download the weights if needed.
    # hf_hub_download("MahmoodLab/UNI", filename="pytorch_model.bin", local_dir=local_dir, force_download=True)
    
    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True
    )
    
    weight_path = os.path.join(local_dir, "pytorch_model.bin")
    state_dict = torch.load(weight_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    
    return model


def get_transform():
    """
    Return the image transformation to be applied.
    """
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), 
                             std=(0.229, 0.224, 0.225)),
    ])
    return transform



class H5ImageBarcodeDataset(Dataset):
    def __init__(self, h5_file, transform=None):
        """
        Args:
            h5_file (str): Path to the HDF5 file.
            transform (callable, optional): Optional transform to be applied on an image.
        """
        self.h5_file = h5_file
        # Get the filename without extension for the label prefix
        self.filename = os.path.splitext(os.path.basename(h5_file))[0]
        
        self.transform = transform
        
        # Open the file once to get the dataset length and then close it.
        with h5py.File(self.h5_file, 'r') as f:
            self.length = f['img'].shape[0]

        # We'll open the file lazily in __getitem__ to avoid issues with multiple workers.
        self.h5 = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Open the file if it hasn't been already opened (or if re-opening in a worker process)
        if self.h5 is None:
            self.h5 = h5py.File(self.h5_file, 'r')
            
        # Retrieve the image, barcode, and coordinates.
        img = self.h5['img'][idx]         # shape: (224, 224, 3)
        barcode = self.h5['barcode'][idx][0]  # shape: (1,), so take the first element
        coords = self.h5['coords'][idx]     # shape: (2,)
        
        # Decode the barcode if it is stored as bytes.
        if isinstance(barcode, bytes):
            barcode = barcode.decode('utf-8')
        
        # Construct the label string as: "{filename}___{barcode}"
        label = f"{self.filename}___{barcode}"
        
        # Convert coordinates to a tuple (e.g., (x, y)).
        coord_tuple = tuple(coords.tolist())
        
        # Apply the transformation on the image.
        img = self.transform(img)
        
        return img, label, coord_tuple


def main():
    # Initialize model and transformation.
    model = initialize_model()
    model.to('cuda:0')
    transform = get_transform()
    
    
    patches_folder = "./data/HEST-1k/patches"
    output_file = "./data-processed-workflow/HEST-1k/ST.h5"

    batch_size = 512
    num_workers = 8  # Adjust as needed

    h5_files = glob(os.path.join(patches_folder, '*.h5'))

    # Open the output HDF5 file once for writing
    with h5py.File(output_file, 'w') as h5f:
        # Iterate over each patch file
        # c = 0
        for h5_file in tqdm(h5_files):
            print(f"Processing file: {h5_file}")
            # Create the dataset and dataloader for the current patch file
            dataset = H5ImageBarcodeDataset(h5_file, transform)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            try:
                # Try to enumerate a sample batch from the dataloader
                _ = next(iter(dataloader))
            except Exception as e:
                print(f"Skipping file {h5_file} due to error: {e}")
                continue
            
            all_features = []
            all_labels = []
            
            # Feature extraction loop for this patch file
            with torch.no_grad():
                for inputs, labels, coords in tqdm(dataloader, desc=f"Extracting features from {h5_file}"):
                    inputs = inputs.to('cuda:0')
                    outputs = model(inputs)
                    all_features.append(outputs.cpu().numpy())
                    all_labels.extend(labels)
            
            # Concatenate features from all batches
            all_features = np.concatenate(all_features, axis=0)
            
            # For each sample, create a dataset in the big HDF5 file using the label as the dataset name
            for feature, label in zip(all_features, all_labels):
                # Create a dataset for this sample.
                # Note: if a label is repeated, you may need to adjust the naming scheme (e.g., add a counter)
                h5f.create_dataset(label, data=feature)
            
            print(f"Finished processing file: {h5_file}")
            # c += 1
            # if c == 3:
            #     break

    print("All features saved in:", output_file)


if __name__ == "__main__":
    main()
