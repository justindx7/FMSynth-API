from torch import nn
import torchaudio
import timm
import torch


class Audio2Spectrogram(nn.Module):
    """Transforms a audio sample into a spectrogram Tensor"""

    def __init__(self, n_fft=800, hop=200):
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, hop_length=hop)
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=None)

    def forward(self, audio):
        return (self.db(self.spec(audio)) + 40.0) / 40.0


N_OPERATORS = 6
CONFIGS_PER_OPERATOR = 21


def calc_config_indices_to_keep() -> list[int]:
    """Return a list of the DX7 config indices that the model predicts"""
    keep_indices = []
    # for each operator keep 12 important configurations of the 21
    for op in range(N_OPERATORS):
        start = op * CONFIGS_PER_OPERATOR
        keep_indices.extend(range(start, start + 8))  # eg_rate_1-4 + eg_lvl_1-4
        keep_indices.append(start + 16)  # output_level
        keep_indices.extend(
            range(start + 18, start + CONFIGS_PER_OPERATOR)
        )  # coarse + fine + tune

    # also keep global configs for algorithm + feedback == [134:136]
    # keep_indices.extend((134, 135)) we keep algo fixed
    keep_indices.append(135)

    return keep_indices


KEEP_INDICES = calc_config_indices_to_keep()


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


class TransposedLayerNorm(nn.Module):
    """
    LayerNorm over the channel dim for (B, C, T) conv outputs
    (transposes to (B, T, C) and back)
    """

    def __init__(self, channels):
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x):  # (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CNNEncoder(nn.Module):
    """idea from wav2vec 2.0 paper encoder that reduces the audio buffer to tokens"""

    def __init__(self, n_samples=32000, channels=128):
        super().__init__()
        self.channels = channels  # amount of features per token

        layers = []
        in_channels = 1

        kernel_widths = (10, 3, 3, 3, 3, 2, 2)
        strides = (5, 2, 2, 2, 2, 2, 2)

        for kernel, stride in zip(kernel_widths, strides):
            layers += [
                nn.Conv1d(in_channels, channels, kernel, stride=stride),
                TransposedLayerNorm(channels),
                nn.GELU(),
            ]
            in_channels = channels

        self.convs = nn.Sequential(*layers)
        with torch.no_grad():
            self.n_tokens = self.convs(torch.zeros(1, 1, n_samples)).shape[-1]

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)

        # transpose it here then we get a token with a vector of features
        return self.convs(x).transpose(1, 2)


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_tokens, n_heads=4, n_layers=4, dropout=0.1):
        super().__init__()
        # we are using absolute positional encodings
        # instead of relative because this was way easier to implement
        # and we have a constant size of input (2sec of audio) so it should work fine.
        # this parameter learns the positional encoding
        # look at Understanding Deep Learning book  12.3.1
        self.abs_pos_emb = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        # init the pos embeddings with small random values like BERT
        nn.init.trunc_normal_(self.abs_pos_emb, std=0.02)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.layers = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )

    def forward(self, x):
        # positional embeddings added to input
        # like described in Understanding Deep learning book
        x = x + self.abs_pos_emb

        x = self.norm(x)
        # dropout regularizer
        x = self.dropout(x)
        return self.layers(x)


class TransformerBackbone(nn.Module):
    def __init__(self, n_samples=32000, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.cnn = CNNEncoder(n_samples=n_samples)  # exposes .channels and .n_tokens
        d_model = self.cnn.channels

        self.transformer = TransformerEncoder(
            d_model=d_model,
            n_tokens=self.cnn.n_tokens,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.num_features = d_model * 2  # mean + max pooling

    def forward(self, x):
        x = self.cnn(x)
        x = self.transformer(x)
        return torch.cat([x.mean(1), x.amax(1)], dim=-1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.audio_to_spec = Audio2Spectrogram()
        # ConvNext backbone
        self.convnext_part = timm.create_model(
            model_name="convnextv2_tiny",
            pretrained=False,
            in_chans=1,
            num_classes=0,
        )
        n_convnext_features: int = self.convnext_part.num_features
        # Transformer backbone that uses a CNN to "tokenize" the input audio buffer into smaller tokens than raw samples
        self.transformer_part = TransformerBackbone()
        n_transformer_features = self.transformer_part.num_features

        # MLP to combine features
        dropout = 0.1
        hidden = 512
        self.fusion = nn.Sequential(
            nn.Linear(n_convnext_features + n_transformer_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

        # seperate output feature extraction layers
        n_ops = 6
        self.op_heads = nn.ModuleList([OperatorHead(hidden) for _ in range(n_ops)])

        self.feedback_head = nn.Linear(hidden, 8)  # one of 8 feedback modes

    def forward(self, audio_buffer):
        if audio_buffer.dim() == 2:
            audio_buffer = audio_buffer.unsqueeze(1)

        spectrogram = self.audio_to_spec(audio_buffer)
        convnext_features = self.convnext_part(spectrogram)
        transformer_features = self.transformer_part(audio_buffer)
        features = self.fusion(
            torch.cat([convnext_features, transformer_features], dim=-1)
        )

        logits = [
            output for head in self.op_heads for output in head(features).values()
        ]

        # add algorithm and feedback output logits
        logits.append(self.feedback_head(features))

        return logits
