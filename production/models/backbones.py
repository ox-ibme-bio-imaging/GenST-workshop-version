import torch
import torch.nn as nn

####################################
# Backbones
####################################

class SimpleGeneEnc(nn.Module):
    def __init__(self, n_in=1000, hidden_dim=128, num_layers=1):
        """
        Simple MLP encoder.
        
        Parameters:
            n_in (int): Input dimensionality.
            hidden_dim (int): Hidden layer size.
            num_layers (int): Number of hidden layers. 
                              The first layer maps from n_in to hidden_dim,
                              and subsequent (num_layers-1) layers are hidden_dim -> hidden_dim.
        """
        super().__init__()
        layers = []
        layers.append(nn.Linear(n_in, hidden_dim))
        layers.append(nn.GELU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.GELU())
            
        self.hidden = nn.Sequential(*layers)
        
        # Initialize hidden layers weights
        for module in self.hidden:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        
        self.output_dim = hidden_dim
    
    def forward(self, x):
        return self.hidden(x)
    

class SimpleGeneDec(nn.Module):
    def __init__(self, n_in=16, hidden_dim=128, num_layers=1):
        """
        Simple MLP Decoder with configurable hidden layers.
        
        Parameters:
            n_in (int): Input (latent) dimensionality.
            n_out (int): Output dimensionality.
            hidden_dim (int): Hidden layer size.
            num_layers (int): Number of hidden layers. 
                              The first layer maps n_in -> hidden_dim,
                              and additional (num_layers-1) layers are hidden_dim -> hidden_dim.
        """
        super().__init__()
        layers = []
        layers.append(nn.Linear(n_in, hidden_dim))
        layers.append(nn.GELU())
        self.hidden_dim = hidden_dim
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.GELU())
            
        self.hidden = nn.Sequential(*layers)
        
        # Initialize hidden layers weights
        for module in self.hidden:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                
    
    def forward(self, x):
        x = self.hidden(x)
        return x
    

class SimpleImgEnc(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64):
        """
        Simple backbone for image encoding.
        Consists of three convolutional layers with downsampling.
        
        Input shape: (batch, in_channels, 32, 32)
        Output: Flattened feature vector of dimension hidden_dim * 4 * 4.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.act1  = nn.GELU()
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.act2  = nn.GELU()
        self.conv3 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.act3  = nn.GELU()
        
        # The output dimension after the conv layers (4x4 feature map)
        self.out_dim = hidden_dim * 4 * 4
        
        # Initialize convolutional layers
        for conv in [self.conv1, self.conv2, self.conv3]:
            nn.init.xavier_uniform_(conv.weight)
    
    def forward(self, x):
        # (batch, in_channels, 32, 32) -> (batch, hidden_dim, 16, 16)
        x = self.act1(self.conv1(x))
        # -> (batch, hidden_dim, 8, 8)
        x = self.act2(self.conv2(x))
        # -> (batch, hidden_dim, 4, 4)
        x = self.act3(self.conv3(x))
        # Flatten to (batch, hidden_dim * 4 * 4)
        x = x.view(x.size(0), -1)
        return x


class SimpleImgDec(nn.Module):
    def __init__(self, code_size=16, hidden_dim=64):
        """
        Simple backbone for image decoding.
        Projects the latent vector to a 4x4 feature map and upsamples using transpose convolutions.
        
        Input: Latent code of dimension code_size.
        Output: Feature map ready for final reconstruction.
        """
        super().__init__()
        self.fc = nn.Linear(code_size, hidden_dim * 4 * 4)
        nn.init.xavier_uniform_(self.fc.weight)
        
        # Upsampling layers (from 4x4 to 16x16)
        self.deconv1 = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=3, 
                                          stride=2, padding=1, output_padding=1)
        self.act1 = nn.GELU()
        self.deconv2 = nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=3, 
                                          stride=2, padding=1, output_padding=1)
        self.act2 = nn.GELU()
        # The final layer will be added in the wrapper.
        
        self.hidden_dim = hidden_dim
    
    def forward(self, z):
        # Project latent vector to feature map
        x = self.fc(z)
        x = x.view(x.size(0), -1, 4, 4)  # reshape to (batch, hidden_dim, 4, 4)
        x = self.act1(self.deconv1(x))   # (batch, hidden_dim, 8, 8)
        x = self.act2(self.deconv2(x))   # (batch, hidden_dim, 16, 16)
        return x



####### Larger image encoder/decoder models #######

### Larger model
class VAEImageEncoder(nn.Module):
    def __init__(self,
                 config
                 ):
        super(VAEImageEncoder, self).__init__()
        activation_map = {
            'relu': nn.ReLU(),
            'leaky': nn.LeakyReLU(),
            'tanh': nn.Tanh(),
            'gelu': nn.GELU(),
            'silu': nn.SiLU()
        }
        
        #config = config['model_params']
        self.config = config
        
        ##### Validate the configuration for the model is correctly setup #######
        assert config['conv_activation_fn'] is None or config['conv_activation_fn'] in activation_map
        self.latent_dim = config['latent_dim']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Encoder is just Conv bn activation blocks
        self.encoder_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(config['convbn_channels'][i], config['convbn_channels'][i + 1],
                          kernel_size=config['conv_kernel_size'][i], stride=config['conv_kernel_strides'][i],padding=1),
                nn.BatchNorm2d(config['convbn_channels'][i + 1]),
                activation_map[config['conv_activation_fn']],
            )
            for i in range(config['convbn_blocks']-1)
        ])
        
        enc_last_idx = config['convbn_blocks']
        self.encoder_layers.append(
            nn.Sequential(
                nn.Conv2d(config['convbn_channels'][enc_last_idx - 1], config['convbn_channels'][enc_last_idx],
                          kernel_size=config['conv_kernel_size'][enc_last_idx-1],
                          stride=config['conv_kernel_strides'][enc_last_idx-1], padding=1),
            )
        )
        
        # add this within Encoder class, for inputting directly into quantizer
        self.pre_quant_conv = nn.Conv2d(config['convbn_channels'][-1],
                                        config['latent_dim'],
                                        kernel_size=1)
        # add for wrapper
        self.out_dim = config['latent_dim']
        
        # tetsing linear - in_dim(=out_dim), num_atoms
        #self.fc_out = nn.Linear(config['latent_dim'], config['latent_dim'])
    
    def forward(self, x):
        out = x
        for layer in self.encoder_layers:
            out = layer(out)
        # added within Encoder
        out = self.pre_quant_conv(out)
        
        #print(out.shape)
        
        x = out
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(x.size(0), -1, x.size(-1))
        # print(x.shape)
        
        #out = self.fc_out(out)
        return out # B x 49 x 100
    
    
# Build the encoder backbone
#backbone_enc = VAEImageEncoder(config=st_config['model_params'])
# Note: latent_dim is set equal to num_atoms to ensure matrix multiplication compatibility.
#img_enc = ImageEncoder(backbone=backbone_enc, num_atoms=8,#st_config['model_params']['latent_dim'], 
#                       stochastic=False, linear=False)


 
### Larger model  
class VAEImageDecoder(nn.Module):
    def __init__(self,
                 config
                 ):
        super(VAEImageDecoder, self).__init__()
        activation_map = {
            'relu': nn.ReLU(),
            'leaky': nn.LeakyReLU(),
            'tanh': nn.Tanh(),
            'gelu': nn.GELU(),
            'silu': nn.SiLU()
        }
        
        #config = config['model_params']
        self.config = config
        ##### Validate the configuration for the model is correctly setup #######
        assert config['transpose_activation_fn'] is None or config['transpose_activation_fn'] in activation_map
        self.latent_dim = config['latent_dim']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        
        
        self.decoder_layers = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(config['transposebn_channels'][i], config['transposebn_channels'][i + 1],
                                   kernel_size=config['transpose_kernel_size'][i],
                                   stride=config['transpose_kernel_strides'][i],
                                   padding=0),
                nn.BatchNorm2d(config['transposebn_channels'][i + 1]),
                activation_map[config['transpose_activation_fn']]
            )
            for i in range(config['transpose_bn_blocks']-1)
        ])
        
        dec_last_idx = config['transpose_bn_blocks']
        self.decoder_layers.append(
            nn.Sequential(
                nn.ConvTranspose2d(config['transposebn_channels'][dec_last_idx - 1], config['transposebn_channels'][dec_last_idx],
                                kernel_size=config['transpose_kernel_size'][dec_last_idx - 1],
                                stride=config['transpose_kernel_strides'][dec_last_idx - 1],
                                padding=0),
                # nn.Tanh()
            )
        )
        
        # add this within Decoder class, for translating output directly from quantizer
        self.post_quant_conv = nn.Conv2d(config['codebook_size'], # changed from latent_dim
                                         config['transposebn_channels'][0],
                                         kernel_size=1)
        # add for wrapper
        self.hidden_dim = config['codebook_size'] # or latent_Dim?
        
        # self.deconv_out = nn.ConvTranspose2d(self.hidden_dim, out_channels=3, 
        #                                   kernel_size=3, stride=2, padding=1, output_padding=1) # appears useless
        # nn.init.xavier_uniform_(self.deconv_out.weight) 
    
    def forward(self, x):
        # added within Decoder
        #print('input:', x.shape) # torch.Size([16, 8, 14, 14])
        out = self.post_quant_conv(x) #torch.Size([16, 8, 14, 14])
        #print('post quant:', out.shape)
        for idx, layer in enumerate(self.decoder_layers):
            out = layer(out)
        #print('layers:', out.shape) # torch.Size([16, 3, 224, 224])
        return out
    
    
# Build the decoder backbone.
# The input dimension of the decoder should be set to 'code_size' to match the codebook output.
#backbone_dec = VAEImageDecoder(config=st_config['model_params'])
#img_dec = ImageDecoder(backbone=backbone_dec, out_channels=3, deconv=False)
