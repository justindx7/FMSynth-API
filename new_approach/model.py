from torch import nn
import torchaudio
import timm

class OperatorHead(nn.Module):
    """
    Head for classifying the (important) configuration classes
    for one DX7 operator mode
    """

    def __init__(self, n_features):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                # DATASET has the "all ratio" filter
                # maybe later we can try to learn the osc_mode
                # "osc_mode" : nn.Linear(n_features, 2),
                # Envelope
                "eg_rate_1": nn.Linear(n_features, 100),
                "eg_rate_2": nn.Linear(n_features, 100),
                "eg_rate_3": nn.Linear(n_features, 100),
                "eg_rate_4": nn.Linear(n_features, 100),
                "eg_lvl_1": nn.Linear(n_features, 100),
                "eg_lvl_2": nn.Linear(n_features, 100),
                "eg_lvl_3": nn.Linear(n_features, 100),
                "eg_lvl_4": nn.Linear(n_features, 100),
                "output_level": nn.Linear(n_features, 100),
                "coarse": nn.Linear(n_features, 32),
                "fine": nn.Linear(n_features, 100),
                "tune": nn.Linear(n_features, 15),
            }
        )

    def forward(self, x):
        """Return a dictionary with the output of each operator predictor"""
        return {name: head(x) for name, head in self.heads.items()}


# paper uses a CNN that acts as a relative positional embedding idunno tf this means
class ConvPositionalEmbedding(nn.Module):
    pass

# LayerNorm over the channel dim for (B, C, T) conv outputs (transposes to (B, T, C) and back)
class TransposedLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x):  # (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)

# idea from wav2vec 2.0 paper encoder that reduces the audio buffer to tokens
class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        layers = []
        in_channels = 1
        channels = 128

        kernel_widths = (10,3,3,3,3,2,2)
        strides =  (5,2,2,2,2,2,2)

        for kernel, stride in zip(kernel_widths , strides):
            layers += [
                nn.Conv1d(in_channels, channels, kernel, stride=stride),
                TransposedLayerNorm(channels),
                nn.GELU(),
            ]
            in_channels = channels
        
        self.convs = nn.Sequential(*layers)

class TransformerEncoder(nn.Module):
    def __init__(self, d_model=256, n_heads=4, n_layers=4, dropout=0.1):
        super().__init__()
        self.pos_conv = ConvPositionalEmbedding()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,  
        )
        self.layers = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        #TODO add forward method


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # ConvNext backbone
        self.convnext_part = timm.create_model(
            model_name="convnextv2_tiny",
            pretrained=False,
            in_chans=1,
            num_classes=0,
        )
        n_convnext_features: int = self.convnext_part.num_features
        # Transformer backbone that uses a CNN to "tokenize" the input audio buffer into smaller tokens than raw samples
        

        # MLP to combine features


        # seperate output feature extraction layers

    def forward(self, x):
        # get convnext features
        features = self.convnext_part(x)

        # compute operator head output logits
        return logits

