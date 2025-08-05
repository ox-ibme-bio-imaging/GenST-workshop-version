#from sklearn.preprocessing import StandardScaler
#from sklearn.preprocessing import RobustScaler
#from distutils.dir_util import copy_tree
from torch.utils.data import Dataset
#from collections import Counter

#from tqdm import tqdm
#import anndata as ad
import pandas as pd
#import scanpy as sc
import numpy as np
import torch
import random

import os
from PIL import Image
#from torchvision import transforms
import timm
from huggingface_hub import login  # , hf_hub_download
#from gene_utils import ZarrReader
import h5py

import sys
# Add the parent directory to sys.path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dataset_utils import ZarrReader, get_image_from_h5_by_barcode, get_barcode_coords_from_h5

from dotenv import load_dotenv
import os

# Load environment variables from ../.env
load_dotenv(dotenv_path="../.env")

HF_TOKEN = os.getenv("HF_TOKEN")


# from task-4-2-compute-hest-features.py
def initialize_model(local_dir="../pathology-foundation-model-weights/vit_large_patch16_224.dinov2.uni_mass100k/"):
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

# original DeepSpot query on anndata
def compute_neighbors(row, coordinates, radius=1):
    query = f"""
    ((x_array - {radius}) <= {row.x_array} <= (x_array + {radius})) and \
    ((y_array - {radius}) <= {row.y_array} <= (y_array + {radius})) and \
    (sampleID == '{row.sampleID}' and barcode != '{row.barcode}')
    """
    neighbors = coordinates.query(query)
    neighbors = neighbors.barcode.values
    neighbors = "___".join(neighbors)
    return neighbors

def radius_check(spot, row, x_min, x_max, y_min, y_max):
    if row.name != spot and row.xaxis >= x_min and row.xaxis <= x_max and \
            row.yaxis >= y_min and row.yaxis <= y_max:
                return True
    return False

def compute_neighbors_ST(spot, slide_df, radius=1, return_string=False, spot_size=None):
    # spot e.g. Human_Breast_Andersson_10142021_ST_A2_10x15, in split_df and slide_df
    # slide_df has ,yaxis,xaxis,r
    
    # select coords of spot
    try:
        spot_info = slide_df.loc[spot]
    except KeyError as e:
        print(f"Spot {spot} not found in slide_df:")
        print(slide_df.head())
        raise e
    # radius is a factor of the spot radius e.g. 1 x 76
    factor = spot_info.r if spot_size is None else 55
    factor_radius = radius * factor
    # spot_info.r was set to 1 (by me), but use 55 instead, since Visium 55microm.
    
    max_x = spot_info.xaxis + factor_radius
    min_x = spot_info.xaxis - factor_radius
    max_y = spot_info.yaxis + factor_radius
    min_y = spot_info.yaxis - factor_radius
    # select all spots in the slide_df
    # slide_df has xaxis, yaxis, r
    # select spots in the range 
    neighbours_bool = slide_df.apply(lambda row: radius_check(spot, row, min_x, max_x, min_y, max_y),
                                     axis=1)
    neighbours = slide_df[neighbours_bool].index.tolist()
    if return_string:
        # return neighbours joined with string "___"
        neighbours_string = "___".join(neighbours)
        return neighbours_string
    else:
        # return list of neighbours
        return neighbours
    
    
def compute_mini_tiles(image, n_tiles=4, super_resolution_mode=False):
    D = image.shape[0]  # assuming the image is a square, so width = height = D
    n = int(np.sqrt(n_tiles))  # number of squares along one dimension
    square_size = D // n
    D, n, square_size

    # List to hold the split images
    squares = []

    if not super_resolution_mode:
        # Loop to crop the image into n x n squares
        for i in range(n):
            for j in range(n):
                left = j * square_size
                right = left + square_size

                lower = i * square_size
                upper = lower + square_size

                # Crop the image
                crop = image[lower:upper, left:right, ]
                squares.append(crop)
    else:

        left = (square_size // n)
        right = left + square_size

        lower = (square_size // n)
        upper = lower + square_size

        crop = image[lower:upper, left:right, ]
        squares.append(crop)

    return squares


def add_zero_padding(original_array, desired_padding):
    if desired_padding == original_array.shape[0]:
        return original_array
    # Calculate the amount of padding needed
    padding_needed = desired_padding - original_array.shape[0]

    padded_array = np.pad(original_array, ((0, padding_needed), (0, 0)), mode='constant', constant_values=0)

    return padded_array


def load_subspot_features(subspot_imgs, spot_barcode, feature_encoder, 
        path = '/well/rittscher/projects/morphogenetics-nips/data-processed/DeepSpotUNISubspotFeatures/ST/'):
    spot_path = os.path.join(path, f"{spot_barcode}.npy")
    if os.path.exists(spot_path):
        # Load the features from the file
        #print('Loading features from file')
        X_subspot = np.load(spot_path)
    else:
        os.makedirs(path, exist_ok=True)    

        # generate features
        #feature_encoder.to('cuda:0')
        X_subspot = []
        for img in subspot_imgs:
            img = img.unsqueeze(0)
            #img = img.to('cuda:0')
            with torch.no_grad():
                subspot_features = feature_encoder(img)
            #subspot_features = subspot_features.cpu()
            subspot_features = subspot_features.squeeze(0).numpy()
            X_subspot.append(subspot_features)
        X_subspot = np.array(X_subspot)
        #X_subspot = torch.stack(X_subspot).cpu().numpy()

        # save features
        np.save(spot_path, X_subspot)
        #print(f"Saved features to {spot_path}")
    
    return X_subspot
    
class STDeepSpotImageH5Dataset(Dataset):
    # for HEST data
    def __init__(
            self, 
            split_df,
            patch_folder,
            radius=1,
            gene_zarr_path=None,
            transform=None,
            tech='ST',
            #h5_file_path='/well/rittscher/projects/morphogenetics-nips/data-processed/HEST-1k/ST.h5'
            ):
        self.split_df = split_df
        print('Number of images and spots', len(self.split_df))
        
        self.image_folder = patch_folder
        
        self.gene_zarr_path = gene_zarr_path
        # Initialize the reader.
        self.reader = ZarrReader(self.gene_zarr_path)
        
        self.transform = transform
        # TODO: set to resize 224 for all? or could use default transforms
        # TODO: separate transform for cropped images?
        
        self.feature_encoder = initialize_model()
        #self.feature_encoder.to(device)
        #self.device = device
        
        self.max_n_neighbours = 10
        # max neighbours across whole dataset - guess 10
        
        self.neighbour_radius = radius
        #self.tech = tech
        
        # UNI features
        self.h5_file_path = '/well/rittscher/projects/morphogenetics-nips/data-processed/HEST-1k/ST.h5' # both Visium and ST saved in ST.h5
        self.subspot_feature_path = f'/well/rittscher/projects/morphogenetics-nips/data-processed/DeepSpotUNISubspotFeatures/{tech}/'
        
        # Coords for each spot - files do not exist. Use patches.
        #self.coord_path = f"/well/rittscher/projects/morphogenetics-nips/data/HEST-1k/patches/"
        
        
    def __len__(self):
        return len(self.split_df)
    
    # for frozen features
    def spot_feature_encoder(self, barcode):
        # saved to 
        # /well/rittscher/projects/morphogenetics-nips/data-processed/HEST-1k/ST.h5 (one for both techniques)
        #and /well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/ST.h5 or Visium.h5
    
        # Assume STImage data, ST tech
        #h5_file_path = '/well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/ST.h5'
    
        # Read UNI image features from HDF5 file
        with h5py.File(self.h5_file_path, 'r') as f:
            image_features = f[barcode][:]
        # Convert to tensors
        image_features_tensor = torch.tensor(image_features, dtype=torch.float32)
    
        #feature_dim = 1024
        return image_features_tensor
    
    def transform_image(self, image):
        # input image as numpy array
        if self.transform is not None:
            # all different image sizes, so use resize(224)            
            im_frame = Image.fromarray(np.uint8(image)).convert('RGB')
            # or Image.fromarray(image.astype('uint8'), 'RGB')
            patch_img = self.transform(im_frame)
        else:
            #patch_img = np.array(im_frame) # each image size differs
            patch_img = torch.Tensor(image)
            #torch.Size([batch_size, 3, 224, 224]
        return patch_img
    
    def load_image(self, image_key, patch_h5_file_path, as_numpy=True):
        
        # Open the h5 file and read the image data by image_key
        with h5py.File(patch_h5_file_path, 'r') as h5_file:
            im_data = get_image_from_h5_by_barcode(h5_file, image_key)

        if as_numpy:
            # Convert to numpy array
            patch_img = np.array(im_data) # each image size differs
        else:
            # Convert to PIL Image
            patch_img = Image.fromarray(np.uint8(im_data)).convert('RGB')

        return patch_img
    
    def __getitem__(self, idx):
        #print(f'Getting item {idx}')
        barcode_info = self.split_df.iloc[idx] # using loc, so using name of index not ordered position
        barcode = barcode_info['barcode']
        slide_name = barcode_info['slide']
        
         # Split the barcode into slide_id and image_key using "___" as delimiter
        slide_id, image_key = barcode.split("___")
        patch_h5_file_path = os.path.join(self.image_folder, f"{slide_name}.h5")
        
        # Find neighbours.

        # for each (HEST-1k) slide, load
        slide_path = os.path.join(self.image_folder, f"{slide_name}.h5")
        slide_df = get_barcode_coords_from_h5(slide_path)
        # columns ,yaxis,xaxis,r, index is barcode
        # use square box of +- 1, as in deepspot
        neighbours = compute_neighbors_ST(image_key, slide_df, radius=self.neighbour_radius, return_string=False, spot_size=55)
        #print(f'{ len(neighbours)} neighbours')
        if len(neighbours) > self.max_n_neighbours:
            print(f'Sampling {self.max_n_neighbours} neighbours only')
            neighbours = random.sample(neighbours, self.max_n_neighbours)
        
        # Load spot image with no transforms
        spot_img = self.load_image(image_key, patch_h5_file_path)
        
        # Load subspot images (mini tiles)
        subspot_imgs = compute_mini_tiles(spot_img, n_tiles=4, super_resolution_mode=False)
        # Transform to PIL Image
        subspot_imgs = [self.transform_image(subspot_img) for subspot_img in subspot_imgs]
        # # incl resize 224
        
        # Load neighbour images
        #neighbour_imgs = []
        #for neighbour in neighbours:
        #    neighbour_img = self.load_image(neighbour)
        #    neighbour_imgs.append(neighbour_img)
        
        # Transform all images
        #spot_img = self.transform_image(spot_img)
        #neighbour_imgs = [self.transform_image(neighbour_img) for neighbour_img in neighbour_imgs]
        
        # Encode all images into features using encoder for subspots (TODO)
        
        X_subspot = load_subspot_features(subspot_imgs, barcode, self.feature_encoder, path =self.subspot_feature_path)
        X_subspot = torch.tensor(X_subspot, dtype=torch.float32)
        
        #X_subspot = []
        #for img in subspot_imgs:
        #    img = img.unsqueeze(0)
            #img = img.to(self.feature_encoder.device)
        #    with torch.no_grad():
        #        subspot_features = self.feature_encoder(img)
            #subspot_features = subspot_features.cpu()
        #    subspot_features = subspot_features.squeeze(0)
        #    X_subspot.append(subspot_features)
        #X_subspot = torch.stack(X_subspot)
        #print('X_subspot shape', X_subspot.shape)# [4, 1024]
        
        # concat features for X_subspot
        
        # Load saved features for spot and neihgbours - then don't need to load images above
        #print(barcode)
        X_spot = self.spot_feature_encoder(barcode).unsqueeze(0)
        #print('X_spot shape', X_spot.shape) # [1024]
        
        X_neighbours = []
        for neighbour in neighbours:
            neighbour_feats = self.spot_feature_encoder(slide_id + "___" + neighbour)
            X_neighbours.append(neighbour_feats)
        #X_neighbours = torch.stack(X_neighbours)
        
        X_neighbours = np.array(X_neighbours).astype(np.float32) # (0,)
        #print('X_neighbours shape', X_neighbours.shape)
        X_neighbours = X_neighbours.reshape(-1, X_subspot.shape[1]) # (0, 1024)
        #print('X_neighbours shape after reshaping', X_neighbours.shape)
        X_neighbours = add_zero_padding(X_neighbours, self.max_n_neighbours) # (20, 1024)
        #print('X_neighbours shape after padding', X_neighbours.shape) 
        X_neighbours = torch.tensor(X_neighbours, dtype=torch.float32)
        
        X = (X_spot, X_subspot, X_neighbours)
        
        # Load gene data
        gene_vector = self.reader.get_vector(barcode)
        
        return X, gene_vector  


class STDeepSpotImageDataset(Dataset):
    def __init__(
            self, 
            split_df,
            patch_folder,
            device='cuda:0',
            radius=1,
            gene_zarr_path=None,
            transform=None,
            tech='ST'
            ):
        self.split_df = split_df
        print('Number of images and spots', len(self.split_df))
        
        self.image_folder = patch_folder
        
        self.gene_zarr_path = gene_zarr_path
        # Initialize the reader.
        self.reader = ZarrReader(self.gene_zarr_path)
        
        self.transform = transform
        # TODO: set to resize 224 for all? or could use default transforms
        # TODO: separate transform for cropped images?
        
        self.feature_encoder = initialize_model()
        #self.feature_encoder.to(device)
        #self.device = device
        
        # UNI features for each spot
        self.h5_file_path = f'/well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/{tech}.h5'
        self.subspot_feature_path = f'/well/rittscher/projects/morphogenetics-nips/data-processed/DeepSpotUNISubspotFeatures/{tech}/'

        # Coords for each spot
        self.coord_path = f"/well/rittscher/projects/morphogenetics-nips/data/STimage-1K4M/{tech}/coord/"
        
        self.max_n_neighbours = 10
        # max neighbours across whole dataset - guess 10
        
        self.neighbour_radius = radius
        
    def __len__(self):
        return len(self.split_df)
    
    # for frozen features
    def spot_feature_encoder(self, barcode):
        # saved to 
        # /well/rittscher/projects/morphogenetics-nips/data-processed/HEST-1k/ST.h5 (one for both techniques)
        #and /well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/ST.h5 or Visium.h5
    
        # Assume STImage data, ST tech
        #h5_file_path = '/well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/ST.h5'
    
        # Read UNI image features from HDF5 file
        with h5py.File(self.h5_file_path, 'r') as f:
            image_features = f[barcode+'.png'][:]
        # Convert to tensors
        image_features_tensor = torch.tensor(image_features, dtype=torch.float32)
    
        #feature_dim = 1024
        return image_features_tensor
    
    def transform_image(self, image):
        # input image as numpy array
        if self.transform is not None:
            # all different image sizes, so use resize(224)            
            im_frame = Image.fromarray(np.uint8(image)).convert('RGB')
            # or Image.fromarray(image.astype('uint8'), 'RGB')
            patch_img = self.transform(im_frame)
        else:
            #patch_img = np.array(im_frame) # each image size differs
            patch_img = torch.Tensor(image)
            #torch.Size([batch_size, 3, 224, 224]
        return patch_img
    
    def load_image(self, barcode, as_numpy=True):
        # Load the cell image
        patch_file = os.path.join(self.image_folder, barcode+'.png')
        patch_img = Image.open(patch_file)

        if as_numpy:
            # Convert to numpy array
            patch_img = np.array(patch_img) # each image size differs

        return patch_img
    
    def __getitem__(self, idx):
        #print(f'Getting item {idx}')
        barcode_info = self.split_df.iloc[idx] # using loc, so using name of index not ordered position
        barcode = barcode_info['barcode']
        slide_name = barcode_info['slide']
        
        # Find neighbours.

        # for each (STImage) slide, load
        slide_df = pd.read_csv(os.path.join(self.coord_path, f"{slide_name}_coord.csv"), index_col=0)

        # /well/rittscher/projects/morphogenetics-nips/data/STimage-1K4M/ST/coord/{slide_name}_coord.csv
        # columns ,yaxis,xaxis,r, index is barcode
        # use square box of +- 1, as in deepspot
        neighbours = compute_neighbors_ST(barcode, slide_df, radius=self.neighbour_radius, return_string=False)
        # print(f'{ len(neighbours)} neighbours')
        if len(neighbours) > self.max_n_neighbours:
            print(f'Sampling {self.max_n_neighbours} neighbours only')
            neighbours = random.sample(neighbours, self.max_n_neighbours)
        
        # Load spot image with no transforms
        spot_img = self.load_image(barcode)
        
        # Load subspot images (mini tiles)
        subspot_imgs = compute_mini_tiles(spot_img, n_tiles=4, super_resolution_mode=False)
        # Transform to PIL Image
        subspot_imgs = [self.transform_image(subspot_img) for subspot_img in subspot_imgs]
        # # incl resize 224
        
        # Load neighbour images
        #neighbour_imgs = []
        #for neighbour in neighbours:
        #    neighbour_img = self.load_image(neighbour)
        #    neighbour_imgs.append(neighbour_img)
        
        # Transform all images
        #spot_img = self.transform_image(spot_img)
        #neighbour_imgs = [self.transform_image(neighbour_img) for neighbour_img in neighbour_imgs]
        
        # Encode all images into features using encoder for subspots (TODO)
        
        X_subspot = load_subspot_features(subspot_imgs, barcode, self.feature_encoder, path =self.subspot_feature_path)
            #path = '/well/rittscher/projects/morphogenetics-nips/data-processed/DeepSpotUNISubspotFeatures/ST/')
        X_subspot = torch.tensor(X_subspot, dtype=torch.float32)
        
        #X_subspot = []
        #for img in subspot_imgs:
        #    img = img.unsqueeze(0)
            #img = img.to(self.feature_encoder.device)
        #    with torch.no_grad():
        #        subspot_features = self.feature_encoder(img)
            #subspot_features = subspot_features.cpu()
        #    subspot_features = subspot_features.squeeze(0)
        #    X_subspot.append(subspot_features)
        #X_subspot = torch.stack(X_subspot)
        #print('X_subspot shape', X_subspot.shape)# [4, 1024]
        
        # concat features for X_subspot
        
        # Load saved features for spot and neihgbours - then don't need to load images above
        X_spot = self.spot_feature_encoder(barcode).unsqueeze(0)
        #print('X_spot shape', X_spot.shape) # [1024]
        
        X_neighbours = []
        for neighbour in neighbours:
            neighbour_feats = self.spot_feature_encoder(neighbour)
            X_neighbours.append(neighbour_feats)
        #X_neighbours = torch.stack(X_neighbours)
        
        X_neighbours = np.array(X_neighbours).astype(np.float32) # (0,)
        #print('X_neighbours shape', X_neighbours.shape)
        X_neighbours = X_neighbours.reshape(-1, X_subspot.shape[1]) # (0, 1024)
        #print('X_neighbours shape after reshaping', X_neighbours.shape)
        X_neighbours = add_zero_padding(X_neighbours, self.max_n_neighbours) # (20, 1024)
        #print('X_neighbours shape after padding', X_neighbours.shape) 
        X_neighbours = torch.tensor(X_neighbours, dtype=torch.float32)
        
        X = (X_spot, X_subspot, X_neighbours)
        
        # Load gene data
        gene_vector = self.reader.get_vector(barcode)
        
        return X, gene_vector    


'''
class DeepSpotDataLoader(Dataset):
    def __init__(self,
                 out_folder,
                 samples,
                 genes_to_keep,
                 morphology_model_name,
                 target_sum=10000,
                 resolution=0,
                 spot_context='spot',
                 radius_neighbors=0,
                 augmentation="default",
                 normalize=None,
                 scaler=None,
                 smooth_n=0):
        super().__init__()
        self.out_folder = out_folder
        self.samples = samples
        self.spot_context = spot_context
        self.genes_to_keep = genes_to_keep
        self.target_sum = target_sum
        self.morphology_model_name = morphology_model_name
        self.resolution = resolution
        self.radius_neighbors = radius_neighbors
        self.max_n_neighbors = 0
        self.augmentation = augmentation
        self.smooth_n = smooth_n
        self.cache = {}
        self.normalize = normalize
        self.scaler = scaler
        data = load_data(samples, self.out_folder, load_image_features=False, factor=self.target_sum)
        self.transcriptomics_df = pd.DataFrame(data["y"][:, self.genes_to_keep],
                                               index=data["barcode"])

        coordinates_df = []
        for sample in tqdm(samples):

            adata_path = f"{out_folder}/data/h5ad/{sample}.h5ad"
            adata_obs = sc.read_h5ad(adata_path)

            sample_idx = self.transcriptomics_df.index.to_series().apply(lambda x: x.split("_")[1] == sample)
            counts = self.transcriptomics_df[sample_idx]
            barcode = counts.index.to_series().apply(lambda x: x.split("_")[0])
            adata_train = ad.AnnData(counts.values, obs=adata_obs.obs.loc[barcode])

            coordinates = adata_train.obs
            coordinates["barcode"] = coordinates.index.values
            coordinates["sampleID"] = sample

            if "neighbors" in self.spot_context:
                for _, spot in coordinates.iterrows():
                    coordinates.loc[spot.name, "neighbors"] = compute_neighbors(spot, coordinates, self.radius_neighbors)
                max_n_neighbors = coordinates["neighbors"].apply(lambda x: len(x.split("___"))).max()
                if self.max_n_neighbors < max_n_neighbors:
                    self.max_n_neighbors = max_n_neighbors

            coordinates.index = [f"{i}_{sample}" for i in adata_train.obs_names]
            coordinates_df.append(coordinates)

        self.coordinates_df = pd.concat(coordinates_df)

        assert (self.transcriptomics_df.index == self.coordinates_df.index).all()

        if self.smooth_n > 0 or self.resolution > 0:

            res = self.resolution if self.resolution > 0 else 1

            self.resampled_idx, transcriptomics_smooth = spatial_upsample_and_smooth(
                self.transcriptomics_df.values,
                self.coordinates_df,
                self.transcriptomics_df.index,
                res,
                self.smooth_n,
                self.augmentation)

            if self.smooth_n > 0:
                print(f"Smoothing with n={self.smooth_n}")
                self.transcriptomics_df[:] = transcriptomics_smooth

            if self.resolution > 0:
                print(f'Resampling with resolution {self.resolution}...')
                self.old_idx = self.transcriptomics_df.index
                self.transcriptomics_df = self.transcriptomics_df.loc[self.resampled_idx]
                self.coordinates_df = self.coordinates_df.loc[self.resampled_idx]
                assert (self.transcriptomics_df.index == self.coordinates_df.index).all()

        self.image_feature_source = f"{self.out_folder}/data/image_features/{self.morphology_model_name}"

        if self.normalize is None:
            pass
        elif self.scaler is not None:
            self.transcriptomics_df.values[:] = self.scaler.inverse_transform(self.transcriptomics_df.values)
        elif self.normalize == 'standard':
            self.scaler = StandardScaler()
            self.transcriptomics_df.values[:] = self.scaler.fit_transform(self.transcriptomics_df.values)
        elif self.normalize == 'robust':
            self.scaler = RobustScaler()
            self.transcriptomics_df.values[:] = self.scaler.fit_transform(self.transcriptomics_df.values)

    def __len__(self):

        return len(self.coordinates_df)

    def __getitem__(self, idx):

        if idx not in self.cache:

            spot_info = self.coordinates_df.iloc[idx]

            X = np.load(f"{self.image_feature_source}/{spot_info.barcode}_{spot_info.sampleID}.npy")

            if self.spot_context == 'spot':
                indeces_spot = np.array([0])
                X_spot = X[indeces_spot].astype(np.float32)
                X = (X_spot)
            elif self.spot_context == 'spot_subspot':
                indeces_subspot = np.arange(1, len(X))
                indeces_spot = np.array([0])
                X_spot, X_subspot = X[indeces_spot].astype(np.float32), X[indeces_subspot].astype(np.float32)
                X = (X_spot, X_subspot)

            elif self.spot_context == 'spot_neighbors':
                indeces_spot = np.array([0])
                X_spot = X[indeces_spot].astype(np.float32)

                X_neighbors = []
                neighbors = spot_info.neighbors.split("___")
                for spot_neighbor_barcode in neighbors:
                    X_neighbor = np.load(
                        f"{self.image_feature_source}/{spot_neighbor_barcode}_{spot_info.sampleID}.npy")
                    X_neighbors.append(X_neighbor[indeces_spot])

                X_neighbors = np.array(X_neighbors).astype(np.float32)
                X_neighbors = X_neighbors.reshape(-1, X_spot.shape[1])
                X_neighbors = add_zero_padding(X_neighbors, self.max_n_neighbors)
                X = (X_spot, X_neighbors)

            elif self.spot_context == 'spot_subspot_neighbors':
                indeces_subspot = np.arange(1, len(X))
                indeces_spot = np.array([0])
                X_subspot = X[indeces_subspot].astype(np.float32)
                X_spot = X[indeces_spot].astype(np.float32)

                X_neighbors = []
                neighbors = spot_info.neighbors.split("___")
                for spot_neighbor_barcode in neighbors:
                    X_neighbor = np.load(
                        f"{self.image_feature_source}/{spot_neighbor_barcode}_{spot_info.sampleID}.npy")
                    X_neighbors.append(X_neighbor[indeces_spot])

                X_neighbors = np.array(X_neighbors).astype(np.float32)
                X_neighbors = X_neighbors.reshape(-1, X_subspot.shape[1])
                X_neighbors = add_zero_padding(X_neighbors, self.max_n_neighbors)
                X = (X_spot, X_subspot, X_neighbors)

            y = self.transcriptomics_df.iloc[idx].values
            y = y.astype(np.float32)

            self.cache[idx] = [X, y]

        else:
            X, y = self.cache[idx]

        return X, y
'''