import torch
from .backbones import SimpleGeneEnc, SimpleGeneDec, SimpleImgDec, SimpleImgEnc, VAEImageEncoder, VAEImageDecoder
import torch.nn as nn
import torch.nn.functional as F

####################################
# Gene Encoder
####################################

class GeneEncoder(nn.Module):
    def __init__(self, enc, latent_dim=16, stochastic=False):
        """
        Encoder with configurable hidden layers.
        
        Parameters:
            enc (nn.Module): model component that generates encoded features from input gene.
            n_out (int): Output dimensionality (latent dimension).
            stochastic (bool): If True, output two heads (mu and logvar) and sample; 
                               otherwise, output deterministic coefficients.
        """
        super().__init__()
        self.enc = enc
        self.stochastic = stochastic
        hidden_dim = enc.output_dim
        
        # Final output head(s)
        if self.stochastic:
            self.fc_mu = nn.Linear(hidden_dim, latent_dim)
            self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
            nn.init.xavier_uniform_(self.fc_mu.weight)
            nn.init.xavier_uniform_(self.fc_logvar.weight)
        else:
            self.fc_out = nn.Linear(hidden_dim, latent_dim)
            nn.init.xavier_uniform_(self.fc_out.weight)
    
    def forward(self, x):
        x = self.enc(x)
        if self.stochastic:
            mu = self.fc_mu(x)
            logvar = self.fc_logvar(x)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            coeffs = torch.sigmoid(z)
            return coeffs, mu, logvar
        else:
            coeffs = torch.sigmoid(self.fc_out(x))
            return coeffs
        

####################################
# Gene Decoder
####################################

class GeneDecoder(nn.Module):
    def __init__(self, dec, n_out=1000):
        """
        Decoder with a backbone component and a final processing layer.
        
        Parameters:
            dec (nn.Module):  model component that processes the latent representation.
            n_out (int): Output dimensionality.
        """
        super().__init__()
        self.dec = dec
        hidden_dim = dec.hidden_dim
        
        self.fc_out = nn.Linear(hidden_dim, n_out)
        nn.init.xavier_uniform_(self.fc_out.weight)
    
    def forward(self, x):
        x = self.dec(x)
        x = self.fc_out(x)
        return x


####################################
# Gene Dictionary Autoencoder
####################################

class GeneDictionaryVAE(nn.Module):
    def __init__(self, 
                gene_encoder,
                gene_decoder,
                num_atoms=100,
                code_size=200,
                stochastic=False, 
                verbose=False):
        """
        :param num_atoms: Number of atoms in the codebook.
        :param stochastic: If True, uses a probabilistic encoder.
        :param verbose: If True, prints loss details.
        """
        super().__init__()
        self.verbose = verbose
        self.stochastic = stochastic
        
        self.encoder = gene_encoder
        self.decoder = gene_decoder
        self.codebook = nn.Parameter(torch.randn(num_atoms, code_size))
        # Initialize the codebook using orthogonal initialization
        nn.init.orthogonal_(self.codebook)
    
    def forward(self, x):
        """
        Forward pass returns a dictionary with:
          - Deterministic mode: {"reconstructed": reconstructed, "input": x, "coeffs": coeffs, "latent_code": latent_code}
          - Stochastic mode: {"reconstructed": reconstructed, "input": x, "coeffs": coeffs, "latent_code": latent_code, "mu": mu, "logvar": logvar}
        """
        if self.stochastic:
            coeffs, mu, logvar = self.encoder(x)
            latent_code = torch.matmul(coeffs, self.codebook)
            reconstructed = self.decoder(latent_code)
            return {
                "reconstructed": reconstructed,
                "input": x,
                "coeffs": coeffs,
                "latent_code": latent_code,
                "mu": mu,
                "logvar": logvar
            }
        else:
            coeffs = self.encoder(x)
            latent_code = torch.matmul(coeffs, self.codebook)
            reconstructed = self.decoder(latent_code)
            return {
                "reconstructed": reconstructed,
                "input": x,
                "coeffs": coeffs,
                "latent_code": latent_code
            }
    
    def loss_function(self, reconstructed, x_in, mu=None, logvar=None, kl_weight=0.01):
        """
        Computes the loss.
        In deterministic mode, returns only the reconstruction loss.
        In stochastic mode (when mu and logvar are provided), returns the reconstruction loss plus the KL divergence.
        
        :param reconstructed: The reconstructed input.
        :param x_in: The original input.
        :param mu: Mean from the encoder (optional).
        :param logvar: Log variance from the encoder (optional).
        :param kl_weight: Weighting factor for the KL divergence term (default: 0.01).
        :return: Dictionary with loss components.
        """
        recons_loss = F.mse_loss(reconstructed, x_in)
        if mu is not None and logvar is not None:
            kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
            loss = recons_loss + kl_weight * kl_loss
            if self.verbose:
                print(f"Reconstruction Loss: {recons_loss:.4f}; KL Loss: {kl_loss:.4f}")
            return {"loss": loss, "Reconstruction_Loss": recons_loss, "KL_Loss": kl_loss}
        else:
            loss = recons_loss
            if self.verbose:
                print(f"Reconstruction Loss: {recons_loss:.4f}")
            return {"loss": loss, "Reconstruction_Loss": recons_loss}
    

####################################
# Image Encoder
####################################

class ImageEncoder(nn.Module):
    def __init__(self, backbone, num_atoms=16, stochastic=False, linear=True, conv=True):
        """
        Encoder wrapper for images.
        Uses a backbone (SimpleImgEnc) to extract features, then adds fully-connected
        head(s) to produce coefficients.
        
        Parameters:
            backbone (nn.Module): The image feature extractor.
            num_atoms (int): Output dimensionality (number of atoms).
            stochastic (bool): If True, outputs two heads (mu and logvar) and samples;
                               otherwise, outputs deterministic coefficients.
        """
        super().__init__()
        self.backbone = backbone
        self.stochastic = stochastic
        in_dim = backbone.out_dim
        
        if self.stochastic:
            self.fc_mu = nn.Linear(in_dim, num_atoms)
            self.fc_logvar = nn.Linear(in_dim, num_atoms)
            nn.init.xavier_uniform_(self.fc_mu.weight)
            nn.init.xavier_uniform_(self.fc_logvar.weight)
        else:
            self.fc_out = nn.Linear(in_dim, num_atoms)
            nn.init.xavier_uniform_(self.fc_out.weight)

        if conv:
            self.conv_out = nn.Conv2d(in_dim, num_atoms, kernel_size=1)
        
        
        self.output_dim = num_atoms
        self.linear = linear
        self.conv = conv
        
    def forward(self, x):
        features = self.backbone(x)
        
        #if features.dim() == 4:
        #    features = features.permute(0, 2, 3, 1)
        #    features = features.reshape(features.size(0), -1, features.size(-1))
            # torch.Size([16, 8, 14, 14]) to torch.Size([16, 196, 8])
        
        if self.stochastic:
            mu = self.fc_mu(features)
            logvar = self.fc_logvar(features)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            coeffs = torch.sigmoid(z)
            return coeffs, mu, logvar
        else:
            if self.linear:
                if features.dim() == 4:
                    features = features.permute(0, 2, 3, 1)
                    features = features.reshape(features.size(0), -1, features.size(-1))
                    # torch.Size([16, 8, 14, 14]) to torch.Size([16, 196, 8])
                features = self.fc_out(features)
            if self.conv:
                features = self.conv_out(features)
            coeffs = torch.sigmoid(features)
            return coeffs


        
####################################
# Image Decoder
####################################

class ImageDecoder(nn.Module):
    def __init__(self, backbone, out_channels=1, deconv=True):
        """
        Decoder wrapper for images.
        Uses a backbone (SimpleImgDec) to process the latent code, then applies a final transpose
        convolution to produce the reconstructed image.
        
        Parameters:
            backbone (nn.Module): The decoder backbone.
            out_channels (int): Number of channels in the output image.
        """
        super().__init__()
        self.dec = backbone
        self.deconv = deconv # True if IBD, False if STImage
        if deconv:
            self.deconv_out = nn.ConvTranspose2d(backbone.hidden_dim, out_channels, 
                                            kernel_size=3, stride=2, padding=1, output_padding=1)
            nn.init.xavier_uniform_(self.deconv_out.weight)
    
    def forward(self, z):
        x = self.dec(z)
        if self.deconv:
            x = self.deconv_out(x)  # Upsample to final size (e.g., 32x32)
        return x


####################################
# Image Dictionary Autoencoder (VAE)
####################################

class ImageDictionaryVAE(nn.Module):
    def __init__(self, 
                 image_encoder,
                 image_decoder,
                 num_atoms=16,
                 code_size=16,
                 stochastic=False, 
                 verbose=False):
        """
        Dictionary VAE for images with a codebook structure.
        
        Parameters:
            image_encoder (nn.Module): The encoder wrapper. Its output can be a 2D tensor (B, num_atoms)
                                       or a 4D tensor (B, num_atoms, H, W) for spatial coefficients.
            image_decoder (nn.Module): The decoder wrapper. It expects latent codes of shape (B, code_size) or 
                                       (B, code_size, H, W) accordingly.
            num_atoms (int): Number of atoms in the codebook.
            code_size (int): Dimensionality of the latent code.
            stochastic (bool): Whether to use a probabilistic encoder.
            verbose (bool): If True, prints loss details.
        """
        super().__init__()
        self.verbose = verbose
        self.stochastic = stochastic
        
        self.encoder = image_encoder
        self.decoder = image_decoder
        # Codebook: learnable parameter of shape (num_atoms, code_size)
        self.codebook = nn.Parameter(torch.randn(num_atoms, code_size))
        # Initialize the codebook using orthogonal initialization
        nn.init.orthogonal_(self.codebook)
    
    def forward(self, x):
        """
        Forward pass returns a dictionary:
          - Deterministic mode: {"reconstructed": reconstructed, "input": x, "coeffs": coeffs, "latent_code": latent_code}
          - Stochastic mode: {"reconstructed": reconstructed, "input": x, "coeffs": coeffs, "latent_code": latent_code, "mu": mu, "logvar": logvar}
        
        For spatial inputs (e.g. coefficients of shape (B, num_atoms, H, W)), the dictionary sum is performed at each spatial location.
        """
        if self.stochastic:
            coeffs, mu, logvar = self.encoder(x)
        else:
            coeffs = self.encoder(x)
        
        # Determine if coefficients are vectorized (2D) or spatial (4D)
        if coeffs.dim() == 2:
            # coeffs shape: (B, num_atoms)
            latent_code = torch.matmul(coeffs, self.codebook)  # -> (B, code_size)
        elif coeffs.dim() == 4:
            # coeffs shape: (B, num_atoms, H, W)
            # Perform dictionary sum at each spatial location:
            # Using tensordot to compute weighted sum over the atom dimension.
            latent_code = torch.einsum('bchw,cm->bmhw', coeffs, self.codebook) # 5 x 200 x 7 x 7
        else:
            raise ValueError("Encoder output must be either 2D or 4D.")
        
        reconstructed = self.decoder(latent_code)
        
        if self.stochastic:
            return {
                "reconstructed": reconstructed,
                "input": x,
                "coeffs": coeffs,
                "latent_code": latent_code,
                "mu": mu,
                "logvar": logvar
            }
        else:
            return {
                "reconstructed": reconstructed,
                "input": x,
                "coeffs": coeffs,
                "latent_code": latent_code
            }
    
    def loss_function(self, reconstructed, x_in, mu=None, logvar=None, kl_weight=0.01):
        """
        Computes the loss.
        In deterministic mode, returns only the reconstruction loss.
        In stochastic mode (when mu and logvar are provided), returns the reconstruction loss plus the KL divergence.
        
        Parameters:
            reconstructed: The reconstructed input.
            x_in: The original input.
            mu: Mean from the encoder (optional).
            logvar: Log variance from the encoder (optional).
            kl_weight: Weighting factor for the KL divergence term.
            
        Returns:
            Dictionary with loss components.
        """
        recons_loss = F.mse_loss(reconstructed, x_in)
        if mu is not None and logvar is not None:
            kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
            loss = recons_loss + kl_weight * kl_loss
            if self.verbose:
                print(f"Reconstruction Loss: {recons_loss:.4f}; KL Loss: {kl_loss:.4f}")
            return {"loss": loss, "Reconstruction_Loss": recons_loss, "KL_Loss": kl_loss}
        else:
            loss = recons_loss
            if self.verbose:
                print(f"Reconstruction Loss: {recons_loss:.4f}")
            return {"loss": loss, "Reconstruction_Loss": recons_loss}


####################################
# Convenience Function
####################################


def get_simple_gene_dae(n_features=1000, 
                        hidden_dim=128, 
                        num_layers=1, 
                        num_atoms=100, 
                        code_size=200, 
                        stochastic=False, 
                        verbose=False):
    """
    Constructs and returns a Gene Dictionary Autoencoder.
    
    Parameters:
        n_features (int): Dimensionality of the input gene.
        hidden_dim (int): Size of hidden layers in the encoder/decoder backbones.
        num_layers (int): Number of hidden layers in the backbone networks.
        num_atoms (int): Number of atoms in the codebook. Also used as the latent dimension.
        code_size (int): Dimensionality of the codebook atoms and the output of the codebook multiplication.
        stochastic (bool): Whether to use the stochastic version of the encoder.
        verbose (bool): If True, prints loss details during training.
    
    Returns:
        GeneDictionaryVAE: An instance of the gene dictionary autoencoder.
    """
    # Build the encoder backbone
    backbone_enc = SimpleGeneEnc(n_in=n_features, hidden_dim=hidden_dim, num_layers=num_layers)
    # Note: latent_dim is set equal to num_atoms to ensure matrix multiplication compatibility.
    gene_enc = GeneEncoder(enc=backbone_enc, latent_dim=num_atoms, stochastic=stochastic)
    
    # Build the decoder backbone.
    # The input dimension of the decoder should be set to 'code_size' to match the codebook output.
    backbone_dec = SimpleGeneDec(n_in=code_size, hidden_dim=hidden_dim, num_layers=num_layers)
    gene_dec = GeneDecoder(dec=backbone_dec, n_out=n_features)
    
    # Construct the dictionary autoencoder
    dae = GeneDictionaryVAE(
        gene_encoder=gene_enc,
        gene_decoder=gene_dec,
        num_atoms=num_atoms,
        code_size=code_size,
        stochastic=stochastic,
        verbose=verbose
    )
    
    return dae


class CompressionHead(nn.Module):
    def __init__(self, in_channels=50, out_channels=1024, spatial_shape=(7, 7)):
        """
        Gated attention compression over spatial dimensions H and W that
        produces a (N, C) tensor by performing a weighted spatial pooling.
        
        Args:
            in_channels (int): Number of input channels (C).
        """
        super(CompressionHead, self).__init__()

        # Value branch with GELU activation
        self.value_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

        # Gate branch producing weights in [0, 1]
        self.gate_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid()
        )

        self.spatial_shape = spatial_shape

    def forward(self, x):
        """
        Forward pass through the compression head.
        
        Args:
            x (torch.Tensor): Input tensor of shape (N, C_in, H, W)
        
        Returns:
            torch.Tensor: Output tensor of shape (N, C_out)
        """
        # Check input shape, if it is 2D, reshape from (N, C*7*7) to (N, C, 7, 7)
        if x.dim() == 2:   
            N, C = x.shape
            H, W = self.spatial_shape
            C = C // (H * W)
            x = x.view(N, C, H, W)
        # Compute value features and attention weights
        value = self.value_proj(x)  # shape: (N, C_out, H, W)
        gate  = self.gate_proj(x)   # shape: (N, C_out, H, W)

        # Multiply elementwise: apply attention weights on the features
        weighted_features = value * gate  # shape: (N, C_out, H, W)

        # Sum over spatial dimensions to get the weighted sum per channel
        # We keep the dimensions for correct normalization
        weighted_sum = weighted_features.sum(dim=(-2, -1), keepdim=True)  # shape: (N, C_out, 1, 1)
        # Also sum the gate to know the total weight over the spatial dims
        normalization = gate.sum(dim=(-2, -1), keepdim=True)  # shape: (N, C_out, 1, 1)

        # Avoid division by zero by adding a small epsilon
        epsilon = 1e-8
        out = weighted_sum / (normalization + epsilon)  # shape: (N, C_out, 1, 1)

        # Squeeze the singleton spatial dimensions
        out = out.squeeze(-1).squeeze(-1)  # final shape: (N, C_out)
        # print('out shape:', out.shape)
        return out



def get_simple_img_dae(in_channels=1, 
                       hidden_dim=64, 
                       num_atoms=16, 
                       code_size=16, 
                       stochastic=False, 
                       verbose=False):
    """
    Constructs and returns an Image Dictionary Autoencoder (VAE) with a codebook structure.
    
    Parameters:
        in_channels (int): Number of channels in the input image.
        hidden_dim (int): Number of channels for the convolutional layers in the encoder/decoder.
        num_atoms (int): Number of atoms in the codebook (also the output dimensionality of the encoder).
        code_size (int): Dimensionality of each codebook atom (and the latent code).
        stochastic (bool): If True, uses a probabilistic encoder.
        verbose (bool): If True, prints loss details during training.
    
    Returns:
        ImageDictionaryVAE: An instance of the image dictionary autoencoder.
    """
    # Build the encoder backbone
    backbone_enc = SimpleImgEnc(in_channels=in_channels, hidden_dim=hidden_dim)
    img_enc = ImageEncoder(backbone=backbone_enc, num_atoms=num_atoms, stochastic=stochastic)
    
    # Build the decoder backbone
    backbone_dec = SimpleImgDec(code_size=code_size, hidden_dim=hidden_dim)
    img_dec = ImageDecoder(backbone=backbone_dec, out_channels=in_channels)
    
    # Construct the dictionary autoencoder
    dae = ImageDictionaryVAE(
        image_encoder=img_enc,
        image_decoder=img_dec,
        num_atoms=num_atoms,
        code_size=code_size,
        stochastic=stochastic,
        verbose=verbose
    )
    
    return dae


### Larger model
def get_large_img_dae(config,
                      in_channels=3, 
                       #hidden_dim=64, 
                       #num_atoms=16, 
                       #code_size=16, 
                       stochastic=False, 
                       verbose=False,):
    """
    Constructs and returns an Image Dictionary Autoencoder (VAE) with a codebook structure.
    
    Parameters:
        in_channels (int): Number of channels in the input image.
        hidden_dim (int): Number of channels for the convolutional layers in the encoder/decoder.
        num_atoms (int): Number of atoms in the codebook (also the output dimensionality of the encoder).
        code_size (int): Dimensionality of each codebook atom (and the latent code).
        stochastic (bool): If True, uses a probabilistic encoder.
        verbose (bool): If True, prints loss details during training.
    
    Returns:
        ImageDictionaryVAE: An instance of the image dictionary autoencoder.
    """
    num_atoms = config['latent_dim']
    print('Num atoms:', num_atoms)
    code_size = config['codebook_size']
    print('Code size:', code_size)
    
    # Build the encoder backbone
    #backbone_enc = SimpleImgEnc(in_channels=in_channels, hidden_dim=hidden_dim)
    #  img_enc = ImageEncoder(backbone=backbone_enc, num_atoms=num_atoms, stochastic=stochastic)
    backbone_enc = VAEImageEncoder(config=config)
    # Note: latent_dim is set equal to num_atoms to ensure matrix multiplication compatibility.
    img_enc = ImageEncoder(backbone=backbone_enc, num_atoms=config['latent_dim'], 
                       stochastic=False, linear=False)
    
    # Build the decoder backbone
    #backbone_dec = SimpleImgDec(code_size=code_size, hidden_dim=hidden_dim)
    #img_dec = ImageDecoder(backbone=backbone_dec, out_channels=in_channels)
    # The input dimension of the decoder should be set to 'code_size' to match the codebook output.
    backbone_dec = VAEImageDecoder(config=config)
    img_dec = ImageDecoder(backbone=backbone_dec, out_channels=in_channels, deconv=False)
    
    # Construct the dictionary autoencoder
    dae = ImageDictionaryVAE(
        image_encoder=img_enc,
        image_decoder=img_dec,
        num_atoms=num_atoms,
        code_size=code_size,
        stochastic=stochastic,
        verbose=verbose
    )
    
    return dae


def get_large_img_decoder(config, in_channels=3):
    backbone_dec = VAEImageDecoder(config=config)
    img_dec = ImageDecoder(backbone=backbone_dec, out_channels=in_channels, deconv=False)
    return img_dec



from torchvision import models
from torchvision.models import RegNet_Y_800MF_Weights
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