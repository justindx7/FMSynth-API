"""DX7 Configuration feature prediction model"""

from torch import nn
import timm

# Model constants

N_ALGORITHMS = 32
N_OPERATORS = 6
N_FEEDBACK_MODES = 8

# Model definitions

class OperatorHead(nn.Module):
    """
    Head for classifying the (important) configuration classes
    for one DX7 operator mode
    """

    def __init__(self, n_features):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                # DATASET has the all ratio filter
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


class Model(nn.Module):
    """
    Uses convnextv2_tiny.fcmae for feature extraction
    and uses added linear 'head' layers to predict final DX7 configuration features
    """

    def __init__(self):
        super().__init__()
        self.convnext_part = timm.create_model(
            model_name="convnextv2_tiny.fcmae",
            pretrained=True,
            in_chans=1,
            num_classes=0,
        )
        n_features: int = self.convnext_part.num_features

        # seperate output feature extraction layers
        self.operator_heads = nn.ModuleList(
            [OperatorHead(n_features) for i in range(N_OPERATORS)]
        )  # configuration predictions for each of the 6 operator modes
        self.algo_head = nn.Linear(n_features, N_ALGORITHMS)  # one of 32 algorithms
        self.feedback_head = nn.Linear(n_features, N_FEEDBACK_MODES)  # one of 8 feedback modes

    def forward(self, x):
        # get convnext features
        features = self.convnext_part(x)
        # compute operator head output logits
        logits = [
            output for head in self.operator_heads for output in head(features).values()
        ]
        # add algorithm and feedback output logits
        logits.extend((self.algo_head(features), self.feedback_head(features)))
        return logits
