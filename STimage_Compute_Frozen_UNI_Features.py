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
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), 
                             std=(0.229, 0.224, 0.225)),
    ])
    return transform


def test_model(model, transform):
    """
    Create a random image, transform it, run it through the model,
    and print the output shape.
    """
    random_image = np.random.rand(224, 224, 3) * 255
    random_image = random_image.astype(np.uint8)
    pil_image = Image.fromarray(random_image)
    transformed_input = transform(pil_image)
    
    # Add batch dimension
    output = model(transformed_input.unsqueeze(0))
    print("Test output shape:", output.shape)


class ImageDataset(Dataset):
    """
    Custom dataset to load PNG images from a directory.
    """
    def __init__(self, image_dir, transform=None):
        self.image_files = glob(os.path.join(image_dir, '*.png'))
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        # Return only the basename to avoid duplicate directory info in the key
        return image, os.path.basename(img_path)


def extract_features(model, dataloader, device):
    """
    Run the model on all images provided by the dataloader, and collect their features.
    """
    model.to(device)
    model.eval()
    all_features = []
    all_filenames = []
    
    with torch.no_grad():
        for inputs, names in tqdm(dataloader, desc="Extracting features"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            all_features.append(outputs.cpu().numpy())
            all_filenames.extend(names)
    
    # Concatenate features from all batches
    all_features = np.concatenate(all_features, axis=0)
    return all_features, all_filenames


def save_features_to_h5(features, filenames, output_path):
    """
    Save each image's feature as a separate dataset within an HDF5 file.
    """
    with h5py.File(output_path, 'w') as h5f:
        for i, filename in enumerate(filenames):
            h5f.create_dataset(filename, data=features[i])
    print(f"Features saved to {output_path}")


def process_folders(model, base_dir, transform, device, batch_size=1600, num_workers=16):
    """
    For each subfolder in base_dir, extract features from images and save them.
    """
    # List subdirectories in the base directory.
    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    folders.sort()
    
    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        dataset = ImageDataset(folder_path, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        
        print(f"Processing folder: {folder_path} ({len(dataset)} images)")
        features, filenames = extract_features(model, dataloader, device)
        
        # Save the features in the base directory with the folder name.
        output_path = os.path.join(base_dir, f'{folder}.h5')
        save_features_to_h5(features, filenames, output_path)


def main():
    # Initialize model and transformation.
    model = initialize_model()
    transform = get_transform()
    
    # Test the model on a random image.
    test_model(model, transform)
    
    # Set up device configuration.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Base directory containing subfolders with images.
    base_dir = './data-processed-workflow/STimage-1K4M/crop/'
    
    # Process all folders to extract and save features.
    process_folders(model, base_dir, transform, device)


if __name__ == "__main__":
    main()
