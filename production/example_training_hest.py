# Visium or ST?
# HEST, STImage, or tissue subset?

# example - STImage--ST--breast (copied from production)

##################################################################

import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torch.utils.tensorboard import SummaryWriter
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.models import RegNet_Y_800MF_Weights
import numpy as np
import os
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import datetime
import pandas as pd
from scipy.stats import spearmanr

# Add the parent directory to sys.path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dataset_utils import STSpotImageDataset, STSpotImageH5Dataset, str2bool, spearman_rank_correlation
from metric_utils import compute_metrics

#from models.BLEEP.model import BLEEPModel, BleepModelSimpleEncDec # vq_vae_model.models.BLEEP.model
from models.modules import get_large_img_decoder, ImageEncoder, ImageDictionaryVAE

import argparse
import csv

def get_regnet_800mf_encoder():
    # Load the pre-trained model
    model = models.regnet_y_800mf(weights=RegNet_Y_800MF_Weights.IMAGENET1K_V2)
    
    # Remove the avgpool and fc layers
    encoder = nn.Sequential(
        model.stem,
        model.trunk_output,
    )
    return encoder


def get_simple_dictionary_vae(n_features, hidden_dim, code_size, num_atoms=100, stochastic=False, verbose=False):
    """
    Build a simple Dictionary VAE using a three-layer MLP encoder and decoder with residual connections and GELU activation.
    This model uses a learnable codebook to form latent representations and reconstruct the input.

    The encoder consists of two residual blocks followed by a linear layer that maps from n_features to num_atoms.
    Its output (coeffs) has shape (N, num_atoms) and is used to weight the codebook.
    The latent code is obtained by: latent_code = coeffs @ codebook, giving shape (N, code_size).

    The decoder consists of an initial linear layer mapping from code_size to hidden_dim, followed by a residual block,
    a GELU activation, and a final linear layer mapping to n_features.

    The constructed modules are passed directly to GeneDictionaryVAE.

    Args:
        n_features (int): Input dimension (e.g. gene panel length).
        hidden_dim (int): Hidden layer size.
        code_size (int): Dimensionality of the latent representation.
        num_atoms (int, optional): Number of dictionary atoms (codebook rows). Default is 100.
        stochastic (bool, optional): Whether to use a variational (stochastic) encoder. Default is False.
        verbose (bool, optional): If True, extra details may be printed inside the VAE. Default is False.

    Returns:
        nn.Module: A GeneDictionaryVAE model.
    """
    # Define a simple residual block.
    class ResidualBlock(nn.Module):
        def __init__(self, input_dim, output_dim):
            super(ResidualBlock, self).__init__()
            self.linear = nn.Linear(input_dim, output_dim)
            self.activation = nn.GELU()
            self.residual = (input_dim == output_dim)
        def forward(self, x):
            out = self.activation(self.linear(x))
            if self.residual:
                out = out + x
            return out

    # Simple encoder MLP that produces coefficients with shape (N, num_atoms).
    class SimpleEncoderMLP(nn.Module):
        def __init__(self, n_features, hidden_dim, out_dim):
            super().__init__()
            self.block1 = ResidualBlock(n_features, hidden_dim)
            self.block2 = ResidualBlock(hidden_dim, hidden_dim)
            self.fc_out = nn.Linear(hidden_dim, out_dim)
        def forward(self, x):
            x = self.block1(x)
            x = self.block2(x)
            x = self.fc_out(x)
            return x  # shape: (N, out_dim) i.e. (N, num_atoms)

    # Simple decoder MLP that maps from latent code (of dimension code_size) to n_features.
    class SimpleDecoderMLP(nn.Module):
        def __init__(self, code_size, hidden_dim, n_features):
            super().__init__()
            self.fc_in = nn.Linear(code_size, hidden_dim)
            self.block1 = ResidualBlock(hidden_dim, hidden_dim)
            self.fc_out = nn.Linear(hidden_dim, n_features)
        def forward(self, x):
            x = self.fc_in(x)
            x = self.block1(x)
            x = F.gelu(x)
            x = self.fc_out(x)
            return x

    # Build the encoder and decoder.
    gene_encoder = SimpleEncoderMLP(n_features, hidden_dim, out_dim=num_atoms)
    gene_decoder = SimpleDecoderMLP(code_size, hidden_dim, n_features)

    # Import your GeneDictionaryVAE class.
    from models.modules import GeneDictionaryVAE  # Ensure this class is available

    model = GeneDictionaryVAE(
        gene_encoder=gene_encoder,
        gene_decoder=gene_decoder,
        num_atoms=num_atoms,
        code_size=code_size,
        stochastic=stochastic,
        verbose=verbose
    )
    return model

########### Helpers ###########
def log_reconstructions(input_images, generated_images, writer, global_step, title="Reconstructions", grid_size=(4,4)):
    """
    Logs a grid of concatenated input and reconstructed images.
    Each pair is concatenated horizontally.

    Parameters:
        input_images (Tensor): Input images of shape (N, C, H, W).
        generated_images (Tensor): Reconstructed images of shape (N, C, H, W).
        writer (SummaryWriter): TensorBoard writer.
        global_step (int): Global iteration step.
        title (str): Title for the logged figure.
        grid_size (tuple): Grid dimensions (rows, cols) for display.
    """
    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.255],
        std=[1/0.229, 1/0.224, 1/0.255]
    )
    rows, cols = grid_size
    total = rows * cols
    input_images = input_images[:total]
    generated_images = generated_images[:total]
    
    concatenated_images = []
    for inp, gen in zip(input_images, generated_images):
        inp_unnorm = torch.clamp(inv_normalize(inp), 0, 1)
        gen_unnorm = torch.clamp(inv_normalize(gen), 0, 1)
        inp_np = inp_unnorm.permute(1,2,0).cpu().detach().numpy()
        gen_np = gen_unnorm.permute(1,2,0).cpu().detach().numpy()
        # Concatenate input and reconstruction side-by-side
        concat = np.concatenate((inp_np, gen_np), axis=1)
        concatenated_images.append(concat)
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()
    for ax, img in zip(axes, concatenated_images):
        ax.imshow((img * 255).astype(np.uint8))
        ax.axis('off')
    plt.tight_layout()
    writer.add_figure(title, fig, global_step)
    plt.close(fig)

def cross_modal_inference(image_input, gene_input, dae_img, dae_gene, compress_head):
    """
    Performs cross-modal inference for a bi-modal embedding/autoencoder model.

    Steps:
      1. Feed the input image through the image autoencoder (dae_img) to get latent coefficients.
      2. Compute a latent representation by performing a weighted sum over the codebook from dae_gene.
      3. Pass this latent representation through the decoder of dae_gene to obtain gene_predicted.
      4. Feed the ground truth gene expression (gene_input) through dae_gene to get gene_coeffs.

    Args:
        image_input (Tensor): Input image tensor.
        gene_input (Tensor): Ground truth gene expression tensor.
        dae_img (nn.Module): Image autoencoder that outputs a dict with key 'coeffs'.
        dae_gene (nn.Module): Gene autoencoder for cross-modal decoding; must have a 'codebook' attribute and a 'decoder'.

    Returns:
        tuple: (cross_modal_coeffs, gene_predicted, gene_coeffs)
            - cross_modal_coeffs (Tensor): Latent coefficients from the image branch.
            - gene_coeffs (Tensor): Latent coefficients obtained by encoding the ground truth gene expression.
            - gene_predicted (Tensor): Predicted gene expression obtained by decoding the latent representation.
            
    """
    #print('image_input', image_input.shape)
    #print('gene_input', gene_input.shape)
    
    # 1. Get latent coefficients from the image branch.
    output_img = dae_img(image_input)
    cross_modal_coeffs = output_img['coeffs']  # 5 x 100 x 7 x 7
    # pooling over spatial dimensions
    N, C, H, W = cross_modal_coeffs.shape
    cross_modal_coeffs = cross_modal_coeffs.view(N, C*H*W) # 5 x 2450
    
    # 2. Compute latent representation via weighted sum over the gene codebook.
    codebook = dae_gene.codebook  # shape: (num_codes, latent_dim)
    compressed_coeffs_img = compress_head(cross_modal_coeffs)  # 5 x 2048
    latent_gene = torch.matmul(compressed_coeffs_img, codebook)  # 5 x 2048
    
    # 3a. Decode the latent representation to get predicted gene expression.
    gene_predicted = dae_gene.decoder(latent_gene) #torch.Size([10, 10311])
    
    # 4. Get gene coefficients from the ground truth gene expression.
    output_gene = dae_gene(gene_input)
    gene_coeffs = output_gene['coeffs']  # shape: (batch, num_codes)
    
    return compressed_coeffs_img, gene_coeffs, gene_predicted 


class NegativeCosineSimilarity(nn.Module):
    """
        Loss function to maximize cosine similarity, computed element-wise.
    """
    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        cosine_sim = F.cosine_similarity(x1, x2, self.dim, self.eps)
        return 1 - cosine_sim

def filter_log1p(input):
    nonzero_inp = torch.where(input > 0, input, torch.tensor(0.0))
    nonzero_log_inp = torch.log1p(nonzero_inp)
    return nonzero_log_inp


########## Arguments ##########
parser = argparse.ArgumentParser()

# Data parameters
parser.add_argument('--gpu', type=int, default=0, choices=[0,1,2,3],
                    help='GPU number to use')
parser.add_argument('--epochs', default=200, type=int, help='Number of epochs for training')
parser.add_argument('--batch-size', default=256, type=int, help='Batch size for training')
parser.add_argument('--subset-data', default=False, type=str2bool, help='Whether to subset data') # TODO: option to use subset of data?
parser.add_argument('--seed', default=0, type=int, help='Random seed for reproducibility')
parser.add_argument('--fold', default=1, type=int, choices=[1,2,3,4,5], help='Fold number for cross-validation')

#parser.add_argument('--split-file', type=str, default='forward_model/STimage_ST_found_barcode_split.csv', help='File containing train-val split')

# Model parameters
parser.add_argument('--num-atoms', type=int, default=1024, help='Number of atoms in the gene codebook')
parser.add_argument('--code-size', type=int, default=2048, help='Dimension of gene codebook')
parser.add_argument('--hidden-dim', type=int, default=1024, help='Hidden dimension for the gene DAE')
#parser.add_argument('--enc-dec', type=str, default='ours', choices=['ours', 'bleep'], help='Use either ours or bleep (ResNet50) for encoder/decoder')
parser.add_argument('--mean-bias', default=False, type=str2bool, help='Whether to set classifier bias weights to mean gene expression')

# Training parameters
parser.add_argument('--similarity', default='mse', choices=['cosine', 'mse'], help='Similarity metric for latent space')
parser.add_argument('--lr', default=0.0001, type=float, help='Learning rate')
parser.add_argument('--weight-decay', default=0.0001, type=float, help='Weight decay for learning')
parser.add_argument('--img-loss-weight', default=1.0, type=float, help='Weight of image loss')
parser.add_argument('--gene-loss-weight', default=1.0, type=float, help='Weight of gene loss')
parser.add_argument('--similarity-factor', default=10.0, type=float, help='Weight of cosine similarity loss between latents')
parser.add_argument('--gene-img-loss-weight', default=100.0, type=float, help='Weight of gene to image loss')

# File locations
parser.add_argument('--root-dir', type=str, default='/well/rittscher/projects/morphogenetics-nips', 
                    help='Project root directory where everything is kept')
#parser.add_argument('--image-folder', type=str, default='crop', help='Path to image patches folder')
#parser.add_argument('--label-file', type=str, default='ST_patch_df_split.csv', help='Path to label file')

#barcode_csv = '/well/rittscher/projects/morphogenetics-nips/barcodes/tissue_type_barcodes/STimage--ST--breast.csv'
#gene_zarr = '/well/rittscher/projects/morphogenetics-nips/data-training-refs/STimage-1K4M/ST/breast/STimage-combined-unified-ST_breast.zarr'
#patch_folder = '/well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/ST'

parser.add_argument('--barcode-csv', type=str, default='barcodes/tissue_type_barcodes/STimage--ST--breast.csv', help='Path to barcode csv file')
parser.add_argument('--gene-zarr', type=str, default='data-training-refs/STimage-1K4M/ST/breast/STimage-combined-unified-ST_breast.zarr', help='Path to gene zarr file')
parser.add_argument('--patch-folder', type=str, default='data-processed/STimage-1K4M/crop/ST', help='Path to image patches folder')
parser.add_argument('--dataset', type=str, help='Technology of data', choices=['STimage', 'HEST'])

parser.add_argument('--tensorboard-log', default=True, type=str2bool, help='Whether to log training in Tensorboard')
parser.add_argument('--dev-mode', default=True, type=str2bool, help='Whether to save in dev folders or production')


args = parser.parse_args()

barcode_csv = os.path.join(args.root_dir, args.barcode_csv)
gene_zarr = os.path.join(args.root_dir, args.gene_zarr)
patch_folder = os.path.join(args.root_dir, args.patch_folder)   
print('Arguments:')
print('  barcode_csv:', barcode_csv)    
print('  gene_zarr:', gene_zarr)
print('  patch_folder:', patch_folder)

########## Logging ##########

current_time = datetime.datetime.now().strftime("%y-%m-%d-%H-%M-%S")
current_filename = os.path.splitext(os.path.basename(__file__))[0]
folder = 'development' if args.dev_mode else 'production'

model_save_path = os.path.join(
    args.root_dir, folder, 'weights', 
    f'{current_filename}',
    args.barcode_csv.split('/')[-1].split('.')[0],
    current_time)
os.makedirs(model_save_path, exist_ok=True)

# Tensorboard
if args.tensorboard_log:
    tensorboard_dir = os.path.join(
        args.root_dir, folder, 'tensorboard', 
        current_filename,
        args.barcode_csv.split('/')[-1].split('.')[0],
        current_time)
    os.makedirs(tensorboard_dir,  exist_ok=True)

    train_log_dir = os.path.join(tensorboard_dir, 'train')
    val_log_dir = os.path.join(tensorboard_dir, 'val')
    test_log_dir = os.path.join(tensorboard_dir, 'test')
    train_summary_writer = SummaryWriter(log_dir=train_log_dir)
    val_summary_writer = SummaryWriter(log_dir=val_log_dir)
    test_summary_writer = SummaryWriter(log_dir=test_log_dir)


########## Data ##########

#### Tranforms ####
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


#### Datasets and dataloaders ####
# added fold to args
#fold = 1

# HARDCODED - moved to args
#barcode_csv = '/well/rittscher/projects/morphogenetics-nips/barcodes/tissue_type_barcodes/STimage--ST--breast.csv'
#gene_zarr = '/well/rittscher/projects/morphogenetics-nips/data-training-refs/STimage-1K4M/ST/breast/STimage-combined-unified-ST_breast.zarr'
#patch_folder = '/well/rittscher/projects/morphogenetics-nips/data-processed/STimage-1K4M/crop/ST'

df = pd.read_csv(barcode_csv)

df_test = df[df[f'fold_{args.fold}'] == 'test']
df_train = df[df[f'fold_{args.fold}'] == 'train']
df_val = df[df[f'fold_{args.fold}'] == 'val']

if args.subset_data:
    # Subset data for testing
    df_train = df_train.sample(n=int(len(df_train)/100), random_state=args.seed)
    df_val = df_val.sample(n=int(len(df_val)/10), random_state=args.seed)
    df_test = df_test.sample(n=int(len(df_test)/10), random_state=args.seed)

if args.dataset is not None:
    dataset = args.dataset
elif 'STimage' in barcode_csv:
    dataset = 'STimage'
elif 'HEST' in barcode_csv:
    dataset = 'HEST'
else:
    raise ValueError('Dataset not specified and could not be inferred from barcode_csv')
print('Dataset:', dataset)

if dataset == 'STimage':
    train_dataset = STSpotImageDataset(
        split_df=df_train,
        patch_folder=patch_folder,
        gene_zarr_path=gene_zarr,
        transform=train_transform
    )
    val_dataset = STSpotImageDataset(
        split_df=df_val,
        patch_folder=patch_folder,
        gene_zarr_path=gene_zarr,
        transform=val_transform
    )
    test_dataset = STSpotImageDataset(
        split_df=df_test,
        patch_folder=patch_folder,
        gene_zarr_path=gene_zarr,
        transform=val_transform
    )
elif dataset == 'HEST':
    train_dataset = STSpotImageH5Dataset(
        split_df=df_train,
        patch_folder=patch_folder,
        gene_zarr_path=gene_zarr,
        transform=train_transform
    )
    val_dataset = STSpotImageH5Dataset(
        split_df=df_val,
        patch_folder=patch_folder,
        gene_zarr_path=gene_zarr,
        transform=val_transform
    )
    test_dataset = STSpotImageH5Dataset(
        split_df=df_test,
        patch_folder=patch_folder,
        gene_zarr_path=gene_zarr,
        transform=val_transform
    )
print('Train dataset size:', len(train_dataset))
print('Validation dataset size:', len(val_dataset))
print('Test dataset size:', len(test_dataset))

# Set seed for reproducibility
np.random.seed(args.seed)

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=8, shuffle=False)

print(f'Train loader has {len(train_loader)} batches')
print(f'Val loader has {len(val_loader)} batches')
print(f'Test loader has {len(test_loader)} batches')

########## Model ##########

device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

random.seed(args.seed)
torch.manual_seed(args.seed)

##### Model class #####

n_genes = train_dataset[0][1].shape[0]

config = {
        # input
        'in_channels': 3, # RGB
        # encoder
        'convbn_blocks': 5,
        'conv_kernel_size': [4, 4, 4, 4, 4],
        'conv_kernel_strides': [2, 2, 2, 2, 2],
        'convbn_channels': [3, 16, 32, 64, 64, 100], # RGB
        'conv_activation_fn': 'gelu',
        # decoder
        'transpose_bn_blocks': 5,
        'transposebn_channels': [200, 64, 64, 32, 16, 3], # RGB
        'transpose_kernel_size': [2, 2, 2, 2, 2],
        'transpose_kernel_strides': [2, 2, 2, 2, 2],
        'transpose_activation_fn': 'gelu',
        # quantized latents
        'latent_dim': 50,
        'codebook_size' : 200,
        # 'beta': args.beta, # commitment_loss_weight
}





dae_gene = get_simple_dictionary_vae(
    n_features=n_genes,
    hidden_dim=args.hidden_dim,
    num_atoms=args.num_atoms,
    code_size=args.code_size
)
dae_gene = dae_gene.to(device)

img_dec = get_large_img_decoder(
    in_channels=3, 
    config=config
    )

regnet_encoder = get_regnet_800mf_encoder()
regnet_encoder.out_dim = 784
img_enc = ImageEncoder(regnet_encoder, num_atoms=config['latent_dim'], linear=False)
dae_img = ImageDictionaryVAE(
    image_encoder=img_enc,
    image_decoder=img_dec,
    num_atoms=config['latent_dim'],
    code_size=config['codebook_size']
)
dae_img = dae_img.to(device)

compress_head = nn.Sequential( # for image encoding to match gene encoding
    torch.nn.Linear(7*7*config['latent_dim'], args.num_atoms), # 7*7*50 (latent_dim=50) = 2450
    torch.nn.LayerNorm(args.num_atoms),
    torch.nn.GELU(),
).to(device)

if args.mean_bias:
    
    print('Setting classifier bias weights to mean gene expression')
    mean_expression = torch.zeros(train_dataset[0][1].shape)
    #print('Mean expression shape:', mean_expression.shape) # torch.Size([8645])
    # Compute mean expression for initial params in model
    for (i, batch) in enumerate(train_loader):
        img, gene = batch
        #print(gene.shape) # torch.Size([B, 8645])
        mean_expression += torch.sum(gene, 0)
        # RW: don't have tumour/normal masks so don't use here
        #tumor += torch.sum(y).detach().numpy()
        #normal += torch.sum(1 - y).detach().numpy()
    #mean_expression /= float(tumor + normal)
    mean_expression /= len(train_loader.dataset) # RW: take mean over size of dataset (samples)
    mean_expression = mean_expression.to(device)

    # Set classifier bias weights to mean gene expression
    #print('Before:', dae_gene.decoder.fc_out.bias.data[:3])
    last = dae_gene.decoder.fc_out
    last.weight.data.zero_()
    last.bias.data = mean_expression.clone()
    #print('After:', dae_gene.decoder.fc_out.bias.data[:3])



# Configure optimizer for both branches.
optimizer = torch.optim.RAdam(
    list(dae_gene.parameters()) + list(dae_img.parameters()) + list(compress_head.parameters()),
    lr=args.lr, weight_decay=args.weight_decay)
if args.similarity == 'cosine':
    similarity_loss = NegativeCosineSimilarity(dim=1)
else:
    similarity_loss = torch.nn.MSELoss()


########## Training ###########

best_val_loss = float("inf")
best_epoch = -1
best_spearman = -2

# Logging intervals: log every log_interval_train batches; on-the-fly validation every log_interval_val batches.
log_interval_train = 10
log_interval_val = log_interval_train * 10


# Create a persistent validation iterator for on-the-fly logging.
#val_iterator = iter(val_loader)

global_step = 0
score = -1
for epoch in range(args.epochs):
    print(f'Epoch {epoch}')
    dae_gene.train()
    dae_img.train()
    train_loss = []
    
    for idx, batch in enumerate(tqdm(train_loader, desc=f"Training Epoch {epoch}")):
        imgs, genes = batch
        imgs = imgs.to(device).float()
        genes = genes.to(device).float()
        # Apply log1p normalization to gene data - not needed again for STImage
        #genes = torch.log1p(genes)
        
        optimizer.zero_grad()
        
        # Forward pass for both modalities.
        results_img = dae_img(imgs)    # Dictionary containing: 'reconstructed', 'input', 'coeffs', 'latent_code', etc.
        results_gene = dae_gene(genes)
        
        # Get latent coefficients.
        coeffs_img = results_img['coeffs'] # 5 x 50 x 7 x 7
        # print('coeffs_img', coeffs_img.shape)
        coeffs_gene = results_gene['coeffs'] # 5 x 1024
        # print('coeffs_gene', coeffs_gene.shape)
        
        # For cross-decoding, compute latent codes using each branch's codebook.
        # For the image decoder:
        latent_img_from_img = torch.einsum('bchw,cm->bmhw', coeffs_img, dae_img.codebook) # 5 x 200 x 7 x 7
        # print('latent_img_from_img', latent_img_from_img.shape)
        # latent_img_from_gene = torch.matmul(coeffs_gene, dae_img.codebook)  
        # print('latent_img_from_gene', latent_img_from_gene.shape)

        # For the gene decoder:
        latent_gene_from_gene = torch.matmul(coeffs_gene, dae_gene.codebook) # 5 x 1024, codebook is 2450 * 1024
        # print('latent_gene_from_gene', latent_gene_from_gene.shape)
        # perhas we should first take max-pooling over the spatial dimensions for latent_img
        N, C, H, W = coeffs_img.shape
        coeffs_img_reshaped = coeffs_img.view(N, C*H*W) # 5 x 2450
        # print('coeffs_img_reshaped', coeffs_img_reshaped.shape)
        compressed_coeffs_img = compress_head(coeffs_img_reshaped)
        # print('compressed_coeffs_img', compressed_coeffs_img.shape) # 5 x 1024
        latent_gene_from_img = torch.matmul(compressed_coeffs_img, dae_gene.codebook) # 5 x 2048
        # print('latent_gene_from_img', latent_gene_from_img.shape)
        
        #latent_img_from_gene = latent_img_from_gene.permute(0, 3, 1, 2)
        
        # Decode using the respective decoders.
        recon_img_from_img = dae_img.decoder(latent_img_from_img) # 5 x 3 x 224 x 224
        # print('recon_img_from_img', recon_img_from_img.shape)
        #recon_img_from_gene = dae_img.decoder(latent_img_from_gene) # [B, 100] but needs to be [B, 100, 7, 7]
        recon_gene_from_gene = dae_gene.decoder(latent_gene_from_gene) # 5 x 10311
        recon_gene_from_img = dae_gene.decoder(latent_gene_from_img) # 5 x 10311

        # # Reshape
        # recon_gene_from_img = recon_gene_from_img.permute(0, 3, 1, 2)
        # #print('recon_gene_from_img', recon_gene_from_img.shape) # torch.Size([38, 10311, 7, 7])
        
        # # Pool over the spatial dimensions to get a single gene expression value per gene.
        # recon_gene_from_img = recon_gene_from_img.mean(dim=(2, 3)) # torch.Size([38, 10311])
        # #print('recon_gene_from_img', recon_gene_from_img.shape) 
        
        # Compute reconstruction losses:
        loss_img_img = dae_img.loss_function(recon_img_from_img, imgs)['loss']
        #loss_img_gene = dae_img.loss_function(recon_img_from_gene, imgs)['loss']
        # added coefficient penalty term to loss
        loss_gene_gene = dae_gene.loss_function(recon_gene_from_gene, genes, coeffs_gene)['loss']
        loss_gene_img = dae_gene.loss_function(recon_gene_from_img, genes, compressed_coeffs_img)['loss']
        
        # Average self and cross reconstruction losses.
        #loss_img_total = (loss_img_img + loss_img_gene) / 2.0
        loss_img_total = loss_img_img
        loss_gene_total = (loss_gene_gene + args.gene_img_loss_weight*loss_gene_img) / 2.0
        
        # Consistency loss to align the coefficient spaces.
        # coeffs_img torch.Size([38, 16, 14, 14]), coeffs_gene torch.Size([38, 16])
        loss_similarity = similarity_loss(compressed_coeffs_img, coeffs_gene).mean()
        #if args.similarity == 'cosine':
       #     loss_similarity = 1 - loss_similarity # so cosine -1 goes to 2, cosine 1 goes to 0
        
        # Total loss: weighted sum of image and gene reconstruction losses, plus similarity loss.
        total_loss = args.img_loss_weight * loss_img_total + \
                     args.gene_loss_weight * loss_gene_total + \
                     args.similarity_factor * loss_similarity
                     
        total_loss.backward()
        optimizer.step()
        
        train_loss.append(total_loss.item())
        
        # Log training metrics every log_interval_train iterations.
        if args.tensorboard_log and (global_step % log_interval_train == 0):
            train_summary_writer.add_scalar('Loss/Batch', total_loss.item(), global_step)
            train_summary_writer.add_scalar('Image Reconstruction Loss/Batch', loss_img_total.item(), global_step)
            train_summary_writer.add_scalar('Gene Reconstruction Loss/Batch', loss_gene_total.item(), global_step)
            train_summary_writer.add_scalar('Similarity Loss/Batch', loss_similarity.item(), global_step)
        
        
        global_step += 1
    
    mean_train_loss = np.mean(train_loss)
    print(f'Train loss {mean_train_loss:.3f}')
    if args.tensorboard_log:
        train_summary_writer.add_scalar('Loss/Epoch', mean_train_loss, epoch)
        
    # Full validation at end of epoch.
    dae_gene.eval()
    dae_img.eval()
    
    val_losses = []
    gene_spearmans = []
    # Lists to cache cross-modal outputs.
    cross_modals = []
    pred_mses = []
    pred_spearmans = []
    
    val_true = []
    val_pred = []
    
    with torch.no_grad():
        # Still use val_loader, not test_loader here?
        
        #if args.dev_mode: # codebook now constant
        #    print(f'CODEBOOK dae_gene ({dae_gene.codebook.shape}) first 3 values:')
        #    print('\t', dae_gene.codebook[:3, :3])
            # (num_atoms=1024, code_size=2048)
        
        for idx, batch in enumerate(val_loader):
            imgs, genes = batch
            imgs = imgs.to(device).type(torch.float32)
            genes = genes.to(device).type(torch.float32)
            #genes = torch.log1p(genes)
            
            results_img = dae_img(imgs)
            results_gene = dae_gene(genes)
            loss_img = dae_img.loss_function(results_img['reconstructed'], results_img['input'])['loss']
            loss_gene = dae_gene.loss_function(results_gene['reconstructed'], results_gene['input'])['loss']
            N, C, H, W = results_img['coeffs'].shape
            loss_similarity = similarity_loss(compress_head(results_img['coeffs'].view(N, C*H*W)), results_gene['coeffs']).mean()
            #if args.similarity == 'cosine':
            #    loss_similarity = 1 - loss_similarity
            loss = args.img_loss_weight * loss_img + args.gene_loss_weight * loss_gene + args.similarity_factor * loss_similarity
            val_losses.append(loss.item())
            
            # Cache cross-modal outputs - warning, memory intensive
            cross_modal_coeffs, gene_coeffs, gene_predicted = cross_modal_inference(imgs, genes, dae_img, dae_gene, compress_head)
            #if idx == 0 and args.dev_mode:
            #    print('GENE COEFFS', gene_coeffs.shape) # shape: (batch, num_atoms)
            #    print('\t', gene_coeffs[:6, :6])
                
            
            gene_spearman = spearman_rank_correlation(results_gene['reconstructed'].detach().cpu(),
                                                       results_gene['input'].detach().cpu())
            gene_spearmans.append(gene_spearman)
            
            cross_modal = similarity_loss(cross_modal_coeffs, gene_coeffs).mean().item()
            cross_modals.append(cross_modal)
            
            val_pred.append(gene_predicted)
            val_true.append(genes)
            
            pred_mse = F.mse_loss(gene_predicted, genes).item()
            pred_mses.append(pred_mse)
            #print('Calculating Spearman for all_gene_predicted, all_val_genes line 531')
            # WARNING: sometimes all_val_genes has zero standard deviation, which causes NaNs in Spearman computation
            #pred_spearman = spearman_rank_correlation(filter_log1p(gene_predicted).detach().cpu(),
            #                                           genes.detach().cpu())
            #pred_spearmans.append(pred_spearman)
    
        mean_val_loss = np.mean(val_losses)
        mean_gene_spearman = np.mean(gene_spearmans)
        mean_cross_modal = np.mean(cross_modals)
        mean_pred_mse = np.mean(pred_mses)
        #mean_pred_spearman = np.mean(pred_spearmans)
        
        # Concat batches of pred and true
        val_pred = torch.cat(val_pred, dim=0)
        # optional - log1p transform preds and filter less than 0
        val_pred = val_pred.detach().cpu()#.numpy()
        val_true = torch.cat(val_true, dim=0).detach().cpu()#.numpy()
        
        # Compute evaluation metrics using compute_metrics.
        val_l1, val_pearson_val, val_topk_recalls, _, val_topk_spearman = compute_metrics(val_pred, val_true, [50, 200, 1000],
                                                                                        return_topk_spearman=True)
        
        print(f'Val loss {mean_val_loss:.4f}')
        print(f'Gene Predictive L1 {val_l1:.4f}')
        print(f'Gene Predictive Pearson {val_pearson_val:.4f}')
        print(f'Gene Reconstruction Spearman {mean_gene_spearman:.4f}')
        print(f'Gene Predictive Top50 Spearman {val_topk_spearman[0]:.4f}')
        print(f'Gene Predictive Top50 Recall {val_topk_recalls[0]:.4f}')
        if args.tensorboard_log:
            val_summary_writer.add_scalar('Loss/Epoch', mean_val_loss, epoch)
            val_summary_writer.add_scalar('Gene Reconstruction Spearman/Epoch', mean_gene_spearman, epoch)
            val_summary_writer.add_scalar('Cross Modality Similarity/Epoch', 1 - mean_cross_modal, epoch)
            val_summary_writer.add_scalar('Predictive MSE/Epoch', mean_pred_mse, epoch)
            val_summary_writer.add_scalar('Predictive Top50 Spearman/Epoch', val_topk_spearman[0], epoch)
            val_summary_writer.add_scalar('Predictive Top200 Spearman/Epoch', val_topk_spearman[1], epoch)
            val_summary_writer.add_scalar('Predictive Top1000 Spearman/Epoch', val_topk_spearman[2], epoch)
            val_summary_writer.add_scalar('Predictive Top50 Recall/Epoch', val_topk_recalls[0], epoch)
            val_summary_writer.add_scalar('Predictive Top200 Recall/Epoch', val_topk_recalls[1], epoch)
            val_summary_writer.add_scalar('Predictive Top1000 Recall/Epoch', val_topk_recalls[2], epoch)
            val_summary_writer.add_scalar('Predictive Pearson/Epoch', val_pearson_val, epoch)


    if mean_pred_mse < best_val_loss:
        best_val_loss = mean_pred_mse
        best_epoch = epoch
        print(f'New best val loss {best_val_loss:.4f} at epoch {epoch}')
        best_weights = os.path.join(model_save_path, 'best.pt')
        torch.save({'dae_img': dae_img.state_dict(), 'dae_gene': dae_gene.state_dict(), 'compress_head': compress_head.state_dict()}, best_weights)

        

########## Testing ###########
# Perform final testing
print('Final testing')


# Use model with lowest validation loss
#model_path = best_weights
print('Loading model from', best_weights)
checkpoint = torch.load(best_weights)
dae_img.load_state_dict(checkpoint['dae_img'])
dae_gene.load_state_dict(checkpoint['dae_gene'])
compress_head.load_state_dict(checkpoint['compress_head'])
compress_head.eval()
dae_gene.eval()
dae_img.eval()


pred_mses = []
#pred_spearmans = []

true = []
pred = []

with torch.no_grad():
    # Still use val_loader, not test_loader here?
    for idx, batch in enumerate(test_loader):
        imgs, genes = batch
        imgs = imgs.to(device).type(torch.float32)
        genes = genes.to(device).type(torch.float32)
        #genes = torch.log1p(genes)
        
        results_img = dae_img(imgs)
        results_gene = dae_gene(genes)
        #loss_img = dae_img.loss_function(results_img['reconstructed'], results_img['input'])['loss']
        #loss_gene = dae_gene.loss_function(results_gene['reconstructed'], results_gene['input'])['loss']
        #N, C, H, W = results_img['coeffs'].shape
        #loss_similarity = similarity_loss(compress_head(results_img['coeffs'].view(N, C*H*W)), results_gene['coeffs']).mean()
        #loss = args.img_loss_weight * loss_img + args.gene_loss_weight * loss_gene + args.similarity_factor * loss_similarity
        #val_losses.append(loss.item())
        
        # Cache cross-modal outputs - warning, memory intensive
        cross_modal_coeffs, gene_coeffs, gene_predicted = cross_modal_inference(imgs, genes, dae_img, dae_gene, compress_head)
        
        pred.append(gene_predicted)
        true.append(genes)
        
        # Gene to gene reconstruction Spearman
        #gene_spearman = spearman_rank_correlation(results_gene['reconstructed'].detach().cpu(),
        #                                            results_gene['input'].detach().cpu())
        #gene_spearmans.append(gene_spearman)
        
        pred_mse = F.mse_loss(gene_predicted, genes).item()
        pred_mses.append(pred_mse)
        #print('Calculating Spearman for all_gene_predicted, all_val_genes line 531')
        # WARNING: sometimes all_val_genes has zero standard deviation, which causes NaNs in Spearman computation
        #pred_spearman = spearman_rank_correlation(gene_predicted.detach().cpu(),
        #                                            genes.detach().cpu())
        #pred_spearmans.append(pred_spearman)

# Concat batches of pred and true
pred = torch.cat(pred, dim=0)
# log1p transform preds and filter less than 0
pred = pred.detach().cpu()#.numpy()
true = torch.cat(true, dim=0).detach().cpu()#.numpy()

print("Pred shape: ", pred.shape)
print("True shape: ", true.shape)

# Compute evaluation metrics using compute_metrics.
l1, pearson_val, topk_recalls, _, topk_spearman = compute_metrics(pred, true, [50, 200, 1000],
                                                                return_topk_spearman=True)
#evaluation_metrics = {
#    "L1": l1,
#    "Pearson": pearson_val,
#    "Topk Recall": topk_recalls, # [50, 200, 1000]
#    "Top50 Spearman": topk_spearman[0],
#}

print(f'Test loss {np.mean(pred_mses):.4f}')
print(f'Gene Predictive L1 {l1:.4f}')
print(f'Gene Predictive Pearson {pearson_val:.4f}')
print(f'Gene Reconstruction Spearman {mean_gene_spearman:.4f}')
print(f'Gene Predictive Top50 Spearman {topk_spearman[0]:.4f}')
print(f'Gene Predictive Top200 Spearman {topk_spearman[1]:.4f}')
print(f'Gene Predictive Top1000 Spearman {topk_spearman[2]:.4f}')
print(f'Gene Predictive Top50 Recall {topk_recalls[0]:.4f}')
print(f'Gene Predictive Top200 Recall {topk_recalls[1]:.4f}')
print(f'Gene Predictive Top1000 Recall {topk_recalls[2]:.4f}')

if args.tensorboard_log:
    test_summary_writer.add_scalar('Predictive Pearson', pearson_val)
    test_summary_writer.add_scalar('Predictive L1', l1)
    test_summary_writer.add_scalar('Predictive Top50 Spearman', topk_spearman[0])
    test_summary_writer.add_scalar('Predictive Top200 Spearman', topk_spearman[1])
    test_summary_writer.add_scalar('Predictive Top1000 Spearman', topk_spearman[2])
    test_summary_writer.add_scalar('Predictive Top50 Recall', topk_recalls[0])
    test_summary_writer.add_scalar('Predictive Top200 Recall', topk_recalls[1])
    test_summary_writer.add_scalar('Predictive Top1000 Recall', topk_recalls[2])

def calc_pearson(true, pred):
    #genewise Pearson correlation
    corr = np.zeros(pred.shape[1])
    for i in range(pred.shape[1]):
        corr[i] = np.corrcoef(pred[:,i], true[:,i],)[0,1]
    corr = corr[~np.isnan(corr)]
    print(f"Mean correlation across cells (ignore): {np.mean(corr):.4f}")

    corr = np.zeros(pred.shape[0])
    for i in range(pred.shape[0]):
        corr[i] = np.corrcoef(pred[i,:], true[i,:],)[0,1]
    corr = corr[~np.isnan(corr)]

    print("number of non-zero genes: ", corr.shape[0])
    mean_corr = np.mean(corr)
    print(f"mean Pearson correlation (primary metric): {mean_corr:.4f}")
    # TODO: indices assume not excluded due to nan
    #heg_ind = np.argsort(np.sum(true, axis=0))[-50:]
    #print("mean correlation top 50 highly expressed genes: ", np.mean(corr[heg_ind]))
    #hvg_ind = np.argsort(np.var(true, axis=0))[-50:]
    #print("mean correlation top 50 highly variable genes: ", np.mean(corr[hvg_ind]))
    
    # TODO: check correlation is between genes, not cells i.e. right dimension in tensor
    
    if args.tensorboard_log:
        test_summary_writer.add_scalar('Predictive Pearson - Mean', mean_corr)
        #val_summary_writer.add_scalar('?Predictive Pearson - top 50 HEG', np.mean(corr[heg_ind]))
        #val_summary_writer.add_scalar('?Predictive Pearson - top 50 HVG', np.mean(corr[hvg_ind]))
        
    return mean_corr
        
# Function to calculate Spearman's rank correlation for each row (sample)
def calc_spearman(pred, true, verbose=False):
    correlations = []
    true_nonzero = []

    tensor_a = pred
    tensor_b = true
    # Loop through each sample (row) in the tensors
    for i in range(tensor_a.shape[0]):  # B samples
        # Extract the i-th row from both tensors
        sample_a_np = tensor_a[i]
        sample_b_np = tensor_b[i]

        # Convert the samples to numpy arrays for scipy's spearmanr function
        #sample_a_np = sample_a.numpy()
        #sample_b_np = sample_b.numpy()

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
            true_nonzero.append(sample_b_np)
            
    #print('Correlations shape: ', np.array(correlations).shape) #(411,)
    #print('True nonzero shape: ', np.array(true_nonzero).shape) #(411, 8645)       
    
    # Compute the mean correlation across all samples in batch
    mean_correlation = np.mean(correlations)
    
    print("number of non-zero genes: ", len(correlations))
    print(f"mean Spearman correlation (primary metric): {mean_correlation:.4f}")
    heg_ind = np.argsort(np.sum(true_nonzero, axis=1))[-50:]
    heg_mean = np.mean(np.array(correlations)[heg_ind])
    print(f"mean correlation top 50 highly expressed genes: {heg_mean:.4f}")
    hvg_ind = np.argsort(np.var(true_nonzero, axis=1))[-50:]
    hvg_mean = np.mean(np.array(correlations)[hvg_ind])
    print(f"mean correlation top 50 highly variable genes: {hvg_mean:.4f}")
    
    if args.tensorboard_log:
        test_summary_writer.add_scalar('Predictive Spearman - Mean', mean_correlation)
        test_summary_writer.add_scalar('Predictive Spearman - top 50 HEG', heg_mean)
        test_summary_writer.add_scalar('Predictive Spearman - top 50 HVG', hvg_mean)

    return mean_correlation
   
mean_pred_mse = np.mean(pred_mses)     
print(f"Mean predictive MSE: {mean_pred_mse:.4f}")
#pred_pearson = calc_pearson(true, pred) # TODO: implement excluding Nans for HEG/HVG
#pred_spearman = calc_spearman(pred, true)


metrics_file = os.path.join(model_save_path, f'{args.fold}.csv')
with open(metrics_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Metric', 'Value'])
    writer.writerow(['Predictive MSE', mean_pred_mse])
    writer.writerow(['Predictive L1', l1])
    writer.writerow(['Predictive Top50 Spearman', topk_spearman[0]])
    writer.writerow(['Predictive Top200 Spearman', topk_spearman[1]])
    writer.writerow(['Predictive Top1000 Spearman', topk_spearman[2]])
    writer.writerow(['Predictive Top50 Recall', topk_recalls[0]])
    writer.writerow(['Predictive Top200 Recall', topk_recalls[1]])
    writer.writerow(['Predictive Top1000 Recall', topk_recalls[2]])
    writer.writerow(['Predictive Pearson', pearson_val])
    #writer.writerow(['Predictive Spearman', pred_spearman])

    print(f"Metrics saved to {metrics_file}")
    
if args.tensorboard_log:
    # Save parameters
    metric_dict = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "pred_mse": mean_pred_mse,
        "pred_pearson": pearson_val,
        "pred_top50_spearman": topk_spearman[0],
        "pred_l1": l1,
        "pred_top50_recall": topk_recalls[0]
    }
    hparams = vars(args).copy()
    test_summary_writer.add_hparams(hparam_dict=hparams, metric_dict=metric_dict)
    
    # Close writers
    train_summary_writer.close()
    val_summary_writer.close()
    test_summary_writer.close()