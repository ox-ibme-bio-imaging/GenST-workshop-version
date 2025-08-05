import zarr
import os
from torch.utils.data import Dataset
from torchvision import transforms
import h5py
import pandas as pd
import numpy as np
from PIL import Image
import torch
import random
from scipy.stats import spearmanr
import argparse


def get_image_from_h5_by_barcode(h5_file, barcode):
    """
    Retrieve the image corresponding to the given barcode from the HDF5 file.

    Parameters:
        h5_file (h5py.File): The opened HDF5 file.
        barcode (str): The barcode to look up.

    Returns:
        numpy.ndarray: The image data corresponding to the barcode.
    """
    # Decode the barcode dataset to plain strings
    barcodes = []
    for b in h5_file['barcode']:
        # print(b)
        try:
            barcodes.append(b[0].decode('utf-8'))
        except AttributeError:
            barcodes.append(str(b))
    
    # Find the index of the given barcode
    try:
        index = barcodes.index(barcode)
    except ValueError:
        raise KeyError(f"Barcode '{barcode}' not found in the HDF5 file.")
    
    # Retrieve the corresponding image from the 'img' dataset
    return h5_file['img'][index]


def get_barcode_coords_from_h5(slide_path):
    barcodes = []
    with h5py.File(slide_path, 'r') as h5_file:

        for b in h5_file['barcode']:
            # print(b)
            try:
                barcodes.append(b[0].decode('utf-8'))
            except AttributeError:
                barcodes.append(str(b))
            
        coords = pd.DataFrame(np.array(h5_file['coords']), columns=['xaxis', 'yaxis'])
        
    coords['barcode'] = barcodes
    coords['r'] = 1 # ~70 for STimage, but assume 1 for HEST, radius proportional anyway
    coords.set_index('barcode', inplace=True)
    
    return coords


class ZarrReader:
    def __init__(self, zarr_path, decode_keys=True):
        """
        Initialize the ZarrReader.

        Parameters:
            zarr_path (str): Path to the Zarr store.
            decode_keys (bool): If True, decode keys stored as bytes to strings.
        """
        # Open the Zarr store in read-only mode.
        self.root = zarr.open_group(zarr_path, mode='r')
        self.data = self.root['data']
        
        # Load the keys array into memory.
        self.keys_array = self.root['keys'][:]
        if decode_keys:
            # Convert bytes (if any) and numpy string types into regular Python strings.
            self.keys = [k.decode('utf-8') if isinstance(k, bytes) else str(k) for k in self.keys_array]
        else:
            self.keys = self.keys_array
        
        # Build a fast lookup dictionary mapping key -> index.
        self.key_to_index = {key: idx for idx, key in enumerate(self.keys)}
    
    def get_vector(self, key):
        """
        Retrieve the data vector corresponding to the given key.

        Parameters:
            key (str): The spot key to look up.
        
        Returns:
            numpy.ndarray: The gene expression vector for the given key.
        """
        idx = self.key_to_index.get(key)
        if idx is None:
            raise KeyError(f"Key '{key}' not found in Zarr store.")
        # Lazy loading: only the required chunk is loaded.
        return self.data[idx]
    
    def get_vectors(self, keys):
        """
        Retrieve multiple data vectors given a list of keys.
        
        Parameters:
            keys (list or iterable): List of keys to look up.
        
        Returns:
            numpy.ndarray: An array of gene expression vectors corresponding to the keys.
        """
        indices = []
        for key in keys:
            idx = self.key_to_index.get(key)
            if idx is None:
                raise KeyError(f"Key '{key}' not found in Zarr store.")
            indices.append(idx)
        return self.data[indices]
    
    def keys_list(self):
        """Return a list of all keys."""
        return list(self.keys)
    
    def __len__(self):
        """Return the total number of spots in the dataset."""
        return len(self.keys)
    

class STSpotImageDataset(Dataset):
    def __init__(
            self, 
            split_df,
            patch_folder,
            gene_zarr_path=None,
            transform=None):
        self.split_df = split_df
        print('Number of images and spots', len(self.split_df))
        
        self.image_folder = patch_folder
        
        self.gene_zarr_path = gene_zarr_path
        # Initialize the reader.
        self.reader = ZarrReader(self.gene_zarr_path)
        
        self.transform = transform
        
    def __len__(self):
        return len(self.split_df)
    
    def __getitem__(self, idx):
        barcode_info = self.split_df.iloc[idx] # using loc, so using name of index not ordered position
        barcode = barcode_info['barcode']
        patch_file = os.path.join(self.image_folder, barcode+'.png')

        # Load the cell image
        im_frame = Image.open(patch_file)

        if self.transform is not None:
            # all different image sizes, so use resize(224)            
            patch_img = self.transform(im_frame)
        else:
            patch_img = np.array(im_frame) # each image size differs
            patch_img = torch.Tensor(patch_img)
        #torch.Size([batch_size, 3, 224, 224]
        
        # Load gene data
        gene_vector = self.reader.get_vector(barcode)
        
        return patch_img, gene_vector    


class STSpotImageH5Dataset(Dataset):
    def __init__(self, split_df, patch_folder, gene_zarr_path=None, transform=None):
        self.split_df = split_df
        print('Number of images and spots', len(self.split_df))
        
        self.patch_folder = patch_folder
        self.gene_zarr_path = gene_zarr_path
        self.reader = ZarrReader(self.gene_zarr_path)
        self.transform = transform
        
    def __len__(self):
        return len(self.split_df)
    
    def __getitem__(self, idx):
        # Get the barcode info from the DataFrame
        barcode_info = self.split_df.iloc[idx]
        barcode = barcode_info['barcode']
        
        # Split the barcode into slide_id and image_key using "___" as delimiter
        slide_id, image_key = barcode.split("___")
        h5_file_path = os.path.join(self.patch_folder, f"{slide_id}.h5")
        
        # Open the h5 file and read the image data by image_key
        with h5py.File(h5_file_path, 'r') as h5_file:
            im_data = get_image_from_h5_by_barcode(h5_file, image_key)
        
        # Convert the image data (assumed to be a numpy array) into a PIL image
        im_frame = Image.fromarray(im_data)
        
        # Apply transform if provided, otherwise convert to torch.Tensor
        if self.transform is not None:
            patch_img = self.transform(im_frame)
        else:
            patch_img = np.array(im_frame)
            patch_img = torch.Tensor(patch_img)
        
        # Load the gene data for the corresponding barcode
        gene_vector = self.reader.get_vector(barcode)
        
        return patch_img, gene_vector


# Function to calculate Spearman's rank correlation for each row (sample)
def spearman_rank_correlation(tensor_a, tensor_b, verbose=False):
    correlations = []

    # Loop through each sample (row) in the tensors
    for i in range(tensor_a.size(0)):  # B samples
        # Extract the i-th row from both tensors
        sample_a = tensor_a[i]
        sample_b = tensor_b[i]

        # Convert the samples to numpy arrays for scipy's spearmanr function
        sample_a_np = sample_a.numpy()
        sample_b_np = sample_b.numpy()

        # Calculate Spearman's rank correlation coefficient using scipy
        correlation, _ = spearmanr(sample_a_np, sample_b_np)
        
        if np.isnan(correlation):
            if verbose:
                print(f"Error calculating correlation for sample {i}")
                print(f'Sample A: shape = {sample_a_np.shape}; Nans = {np.isnan(sample_a_np).sum()}; std = {np.std(sample_a_np)}')
                print(f'Sample B: shape = {sample_b_np.shape}; Nans = {np.isnan(sample_b_np).sum()}; std = {np.std(sample_b_np)}')
            #correlation = 0.0 # or set to current mean correlation
        else:
            # Append the correlation value to the list, if not NaN
            correlations.append(correlation)
    
    # Compute the mean correlation across all samples in batch
    mean_correlation = np.mean(correlations)

    return mean_correlation


class MyRotateTransform:
    def __init__(self, angles):  #: Sequence[int]):
        self.angles = angles

    def __call__(self, x):
        angle = random.choice(self.angles)
        return transforms.functional.rotate(x, angle) 
    

train_transform = transforms.Compose([
    transforms.Resize((224, 224)), # include for STImage
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(.02, 0.05, 0.1, 0.1), # .1, 0.25, 0.5, 0.25 or .02, 0.05, 0.1, 0.1
    transforms.RandomAdjustSharpness(sharpness_factor=2., p=0.2),
    transforms.RandomAutocontrast(p=0.5),
    MyRotateTransform(angles=[-90, 0, 90, 180]),
    transforms.ToTensor(), # 0,1 range
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # by ImageNet or other? +- N(0,1) range
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)), # include for STImage
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

  


def str2bool(v):
    if isinstance(v, list):
        return [str2bool(elt) for elt in v]
    elif isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')