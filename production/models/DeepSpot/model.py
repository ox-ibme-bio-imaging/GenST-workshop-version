import torch
import torch.nn as nn
import numpy as np
import random
import os
import torch.backends.cudnn as cudnn

from typing import Union, List, Tuple
from enum import Enum

# utils
def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False 

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

class Operation(str, Enum):
    SUM = "sum"
    MAX = "max"
    NONE = "none"
    MEAN = "mean"


class Phi(nn.Module):
    def __init__(self, input_size: int, output_size: int, p: float = 0.0):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, output_size),
            nn.Dropout(p=p),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class Rho(nn.Module):
    def __init__(self, input_size: int, output_size: int, p: float = 0.0):
        super().__init__()
        self.model = nn.Sequential(
            nn.Dropout(p=p),
            nn.ReLU(inplace=True),
            nn.Linear(input_size, output_size),
            nn.Dropout(p=0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

'''
# add image encoder (ours)
class SimpleImageEncoder(nn.Module):
    def __init__(self, backbone, num_atoms=16):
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
        in_dim = backbone.out_dim
        
        self.fc_out = nn.Linear(in_dim, num_atoms)
        nn.init.xavier_uniform_(self.fc_out.weight)
        
        #self.output_dim = num_atoms
        # n_genes
        
        self.compress_head = nn.Sequential( # for image encoding to match gene encoding
            torch.nn.Linear(7*7*config['latent_dim'], args.num_atoms), # 7*7*50 (latent_dim=50) = 2450
            torch.nn.LayerNorm(args.num_atoms),
            torch.nn.GELU(),
        ).to(device)

    def forward(self, x):
        features = self.backbone(x)
        
        #if features.dim() == 4:
        #    features = features.permute(0, 2, 3, 1)
        #    features = features.reshape(features.size(0), -1, features.size(-1))
            # torch.Size([16, 8, 14, 14]) to torch.Size([16, 196, 8])
        
        if features.dim() == 4:
            features = features.permute(0, 2, 3, 1)
            features = features.reshape(features.size(0), -1, features.size(-1))
            # torch.Size([16, 8, 14, 14]) to torch.Size([16, 196, 8])
        features = self.fc_out(features)
        #coeffs = torch.sigmoid(features)
        return features
'''

class DeepSpot(nn.Module):
    def __init__(self,
                 input_size: int,
                 output_size: int,
                 loss_func: str = "mse",
                 lr: float = 1e-4,
                 p: float = 0.3,
                 p_phi: Union[None, float] = None,
                 p_rho: Union[None, float] = None,
                 n_ensemble: int = 10,
                 n_ensemble_phi: Union[None, int] = None,
                 n_ensemble_rho: Union[None, int] = None,
                 phi2rho_size: int = 512,
                 weight_decay: float = 1e-6,
                 random_seed: int = 0, # was 2024, changed to 0
                 scaler=None,
                 spot_context: str = 'spot_subspot_neighbors'):
        super().__init__()

        #self.save_hyperparameters()
        self.scaler = scaler
        fix_seed(random_seed)

        #if loss_func == "mse":
        self.loss_func = nn.MSELoss()
        #elif loss_func == "cos":
        #    self.loss_func = loss_cosine_function
        #elif loss_func == "mse_cos":
        #elif loss_func == "pearson":
        #    self.loss_func = loss_mse_cosine_function
        #    self.loss_func = loss_pearson_function
        #elif loss_func == "mse_pearson":
        #    self.loss_func = loss_mse_pearson_function
        #elif loss_func == "poisson":
        #    self.loss_func = loss_poisson_function

        self.p_phi = p_phi or p
        self.p_rho = p_rho or p
        self.n_ensemble_phi = n_ensemble_phi or n_ensemble
        self.n_ensemble_rho = n_ensemble_rho or n_ensemble

        self.training_loss = []
        self.validation_loss = []

        self.phi2rho_size = phi2rho_size
        self.phi_spot = nn.ModuleList([Phi(input_size, phi2rho_size, self.p_phi) for _ in range(self.n_ensemble_phi)])

        self.rho = nn.ModuleList([Rho(phi2rho_size * self._get_phi_multiplier(spot_context),
                                 output_size, self.p_rho) for _ in range(self.n_ensemble_rho)])

        self._forward_fn = self._get_forward_function(spot_context)
        
        self.input_size = input_size

    def _get_phi_multiplier(self, spot_context: str) -> int:
        context_multipliers = {
            'spot': 1,
            'spot_subspot': 2,
            'spot_neighbors': 2,
            'spot_subspot_neighbors': 3
        }
        return context_multipliers.get(spot_context, 1)

    def _get_forward_function(self, spot_context: str):
        forward_functions = {
            'spot': self._forward_spot,
            'spot_subspot': self._forward_spot_subspot,
            'spot_neighbors': self._forward_spot_neighbors,
            'spot_subspot_neighbors': self._forward_spot_subspot_neighbors,
        }
        return forward_functions.get(spot_context, self._forward_spot)

    def loop_step(self, batch: Tuple[torch.Tensor, torch.Tensor], stage: str) -> torch.Tensor:
        X, y = batch

        X = [x.float() for x in X] if isinstance(X, list) else X.float()
        y = y.float()

        y_hat = self(X)
        loss = self.loss_func(y_hat, y)

        self.log(stage, loss, on_epoch=True, prog_bar=True)

        loss_score = loss.cpu().detach().item()

        if stage == "train":
            self.training_loss.append(loss_score)
        elif stage == "val":
            self.validation_loss.append(loss_score)

        return loss

    #def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
    #    return self.loop_step(batch, "train")

    #def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
    #    return self.loop_step(batch, "val")

    def forward(self, x: Union[torch.Tensor, List[torch.Tensor]]) -> torch.Tensor:
        x = self._forward_fn(x)
        return x

    # don't use any transforms at data loading time, already done in preprocessing
    def inverse_transform(self, x) -> torch.Tensor:
        if self.scaler is not None:
            x = self.scaler.inverse_transform(x)
        return x

    def _forward_spot(self, x: torch.Tensor) -> torch.Tensor:
        x_phi = self._apply_phi(x, self.phi_spot, operation=Operation.SUM)
        return self._apply_rho(x_phi)

    def _forward_spot_subspot(self, x: List[torch.Tensor]) -> torch.Tensor:
        x_spot, x_subspot = x
        x_subspot = self._apply_phi(x_subspot, self.phi_spot, operation=Operation.SUM)
        x_spot = self._apply_phi(x_spot, self.phi_spot)
        x_phi = torch.cat((x_spot, x_subspot), dim=1)
        return self._apply_rho(x_phi)

    def _forward_spot_neighbors(self, x: List[torch.Tensor]) -> torch.Tensor:
        x_spot, x_neighbors = x
        x_spot = self._apply_phi(x_spot, self.phi_spot)
        x_neighbors = self._apply_phi(x_neighbors, self.phi_spot, operation=Operation.MAX)
        x_phi = torch.cat((x_spot, x_neighbors), dim=1)
        return self._apply_rho(x_phi)

    # this one called in forward function, takes features from spot, subspot and neighbors
    def _forward_spot_subspot_neighbors(self, x: List[torch.Tensor]) -> torch.Tensor:
        x_spot, x_subspot, x_neighbors = x # [B, 1024], [B, 4, 1024], [B, 20, 1024]
        #print('x_spot.shape', x_spot.shape)
        #print('x_subspot.shape', x_subspot.shape)
        #print('x_neighbors.shape', x_neighbors.shape)
        x_subspot = self._apply_phi(x_subspot, self.phi_spot, operation=Operation.SUM)
        x_spot = self._apply_phi(x_spot, self.phi_spot)
        x_neighbors = self._apply_phi(x_neighbors, self.phi_spot, operation=Operation.MAX)
        x_phi = torch.cat((x_spot, x_subspot, x_neighbors), dim=1)
        return self._apply_rho(x_phi)

    def _apply_phi(self, x: torch.Tensor, phi_modules: nn.ModuleList,
                   operation: Operation = Operation.NONE) -> torch.Tensor:
        batch_size = x.shape[0]
        sample_size = x.shape[1]
        x = x.view(-1, self.input_size)
        x_phi = torch.stack([phi(x) for phi in phi_modules], dim=1)
        x_phi, _ = torch.median(x_phi, dim=1)

        x_phi = x_phi.view(batch_size, sample_size, -1)

        if operation == Operation.SUM:
            x_phi = x_phi.sum(dim=1)
        elif operation == Operation.MEAN:
            x_phi = x_phi.mean(dim=1)
        elif operation == Operation.MAX:
            x_phi, _ = x_phi.max(dim=1)
        elif operation == Operation.NONE:
            x_phi = x_phi.view(batch_size, -1)

        return x_phi

    def _apply_rho(self, x_phi: torch.Tensor) -> torch.Tensor:
        x_rho = torch.stack([rho(x_phi) for rho in self.rho], dim=1)
        x_rho = torch.mean(x_rho, dim=1)
        return x_rho

    #def configure_optimizers(self) -> dict:
    #    optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
    #    return {"optimizer": optimizer}