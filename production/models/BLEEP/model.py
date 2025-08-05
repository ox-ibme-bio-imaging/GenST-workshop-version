import torch
from torch import nn
import timm
import torch.nn.functional as F

import os
import sys
# Add the parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
from production.models.modules import get_simple_gene_dae, get_large_img_dae
from production.models.backbones import VAEImageEncoder


# https://github.com/bowang-lab/BLEEP/blob/main/models.py

'''
Config (CFG)

#commented out variables are handled by argparse in main.py
debug = True
# batch_size = 128
# num_workers = 0
lr = 1e-3
weight_decay = 1e-3
patience = 2
factor = 0.5
# epochs = 10
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = 'resnet50'
image_embedding = 2048
spot_embedding = 3467 #number of shared hvgs (change for each dataset)

pretrained = True
trainable = True 
temperature = 1.0

# image size
size = 224

# for projection head; used for both image and text encoders
num_projection_layers = 1
projection_dim = 256 
dropout = 0.1


#  'vit_base_patch32_224',
#  'vit_base_patch32_224_clip_laion2b',
#  'vit_base_patch32_224_in21k',
#  'vit_base_patch32_224_sam',
'''

class ImageEncoder(nn.Module):
    """
    Encode images to a fixed size vector
    """

    def __init__(
        self, model_name='resnet50', pretrained=True, trainable=True,
    ):
        super().__init__()
        self.model = timm.create_model(
            model_name, pretrained, num_classes=0, global_pool="avg"
        )
        for p in self.model.parameters():
            p.requires_grad = trainable

    def forward(self, x):
        return self.model(x)
    
    
class ProjectionHead(nn.Module):
    def __init__(
        self,
        embedding_dim,
        projection_dim=256,
        dropout=0.1
    ):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)
    
    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        x = self.layer_norm(x)
        return x    
    

class ImageProjectionHead(nn.Module):
    # ours
    def __init__(self, backbone_out_dim, num_atoms=16, stochastic=False, linear=True):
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
        self.stochastic = stochastic
        in_dim = backbone_out_dim # config latent dim
        
        # backbone_out_dim and num_atoms are the same for us (100), 
        # but like BLEEP might use num_atoms = 256 (then more than input dim) and backbone_out_dim = 2056
        
        if self.stochastic:
            self.fc_mu = nn.Linear(in_dim, num_atoms)
            self.fc_logvar = nn.Linear(in_dim, num_atoms)
            nn.init.xavier_uniform_(self.fc_mu.weight)
            nn.init.xavier_uniform_(self.fc_logvar.weight)
        else:
            self.fc_out = nn.Linear(in_dim, num_atoms)
            nn.init.xavier_uniform_(self.fc_out.weight)
        
        self.output_dim = num_atoms
        self.linear = linear
        
        # Think this is for codebook
        self.compress_head = nn.Sequential(
            torch.nn.Linear(2450, 1024), # 2450 = 49*50
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
        )#.to(device)

    def forward(self, x):
        # removed backbone, assume features as input
        
        features = x # 256, 50, 7, 7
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
                    features = features.reshape(features.size(0), -1, features.size(-1)) # 256, 49, 50
                    # torch.Size([16, 8, 14, 14]) to torch.Size([16, 196, 8])
                features = self.fc_out(features) # 256, 49, 50
            coeffs = torch.sigmoid(features)            
            
            # Adding this to match BLEEP, but still from our code
            N, HW, D = coeffs.shape
            coeffs_img_reshaped = coeffs.view(N, HW*D) # 256, 2540
            #print('coeffs before compress_head:', coeffs.shape)
            
            coeffs_compressed = self.compress_head(coeffs_img_reshaped) # reduce dim to 1024, comparable with genes
            #print('coeffs after compress_head:', coeffs.shape)
            
            return coeffs_compressed
    

def cross_entropy(preds, targets, reduction='none'):
    log_softmax = nn.LogSoftmax(dim=-1)
    loss = (-targets * log_softmax(preds)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()


class BleepModelSimpleEncDec(nn.Module):
    # using our encoders/decoders
    def __init__(
        self,
        config,
        temperature=1.0,
        #image_embedding=2048, # from Resnet
        spot_embedding=3467, # #number of shared hvgs (change for each dataset)
    ):
        super().__init__()
        
        # Only need encoder part
        self.spot_projection = get_simple_gene_dae(
            n_features=spot_embedding, 
            hidden_dim=1024,
            num_atoms=1024,
            code_size=2048,
        ).encoder
        
        #self.image_encoder = get_large_img_dae(
        #    in_channels=3, 
        #    config=config
        #).encoder
        self.image_encoder = VAEImageEncoder(config=config)
        self.image_projection = ImageProjectionHead(backbone_out_dim=config['latent_dim'], num_atoms=config['latent_dim'], stochastic=False, linear=True)
        
        # Note: latent_dim is set equal to num_atoms to ensure matrix multiplication compatibility.
        #img_enc = ImageEncoder(backbone=backbone_enc, num_atoms=config['latent_dim'], 
        #               stochastic=False, linear=False)
        
        #self.dae_gene = dae_gene.to(device)
        #self.dae_img = dae_img.to(device)


        
        print('Number of genes:', spot_embedding) # 8645
        
        self.temperature = temperature

    def forward(self, batch):
        # Getting Image and spot Features
        image = batch[0]
        reduced_expression = batch[1]
        
        image_features = self.image_encoder(image) # torch.Size([256, 50, 7, 7])
        spot_features = reduced_expression # torch.Size([256, 8645])
        #         spot_features = self.spot_encoder(batch["reduced_expression"])
        
        # Getting Image and Spot Embeddings (with same dimension) 
        image_embeddings = self.image_projection(image_features) # 1024x256 # torch.Size([256, 1024])
        spot_embeddings = self.spot_projection(spot_features) # 12544x50 # torch.Size([256, 1024])

        # Calculating the Loss
        logits = (spot_embeddings @ image_embeddings.T) / self.temperature
        images_similarity = image_embeddings @ image_embeddings.T
        spots_similarity = spot_embeddings @ spot_embeddings.T
        targets = F.softmax(
                        ((images_similarity + spots_similarity) / 2) / self.temperature, dim=-1
        )
        spots_loss = cross_entropy(logits, targets, reduction='none')
        images_loss = cross_entropy(logits.T, targets.T, reduction='none')
        loss =  (images_loss + spots_loss) / 2.0 # shape: (batch_size)
        return loss.mean()
    




class BLEEPModel(nn.Module):
    # called CLIPModel in Github
    def __init__(
        self,
        temperature=1.0,
        image_embedding=2048, # from Resnet
        spot_embedding=3467, # #number of shared hvgs (change for each dataset)
    ):
        super().__init__()
        self.image_encoder = ImageEncoder()
#         self.spot_encoder = SpotEncoder()
        self.image_projection = ProjectionHead(embedding_dim=image_embedding) #aka the input dim, 2048 for resnet50
        self.spot_projection = ProjectionHead(embedding_dim=spot_embedding) #3467 shared hvgs
        self.temperature = temperature

    def forward(self, batch):
        # Getting Image and spot Features
        image = batch[0]
        reduced_expression = batch[1]
        
        image_features = self.image_encoder(image)
        spot_features = reduced_expression
#         spot_features = self.spot_encoder(batch["reduced_expression"])
        
        # Getting Image and Spot Embeddings (with same dimension) 
        image_embeddings = self.image_projection(image_features)
        spot_embeddings = self.spot_projection(spot_features)

        # Calculating the Loss
        logits = (spot_embeddings @ image_embeddings.T) / self.temperature
        images_similarity = image_embeddings @ image_embeddings.T
        spots_similarity = spot_embeddings @ spot_embeddings.T
        targets = F.softmax(
                        ((images_similarity + spots_similarity) / 2) / self.temperature, dim=-1
        )
        spots_loss = cross_entropy(logits, targets, reduction='none')
        images_loss = cross_entropy(logits.T, targets.T, reduction='none')
        loss =  (images_loss + spots_loss) / 2.0 # shape: (batch_size)
        return loss.mean()
    
    
'''
if __name__ == '__main__':
    images = torch.randn(8, 3, 224, 224)
    input_ids = torch.randint(5, 300, size=(8, 25))
    attention_mask = torch.ones(8, 25)
    batch = {
        'image': images,
        'input_ids': input_ids,
        'attention_mask': attention_mask
    }

    CLIP = BLEEPModel()
    loss = CLIP(batch)
    print("")
'''