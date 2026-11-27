import torch
import torch.nn as nn
import timm

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu" 
#print(timm.list_models(pretrained=True))
# Pre trained option to maybe explore
#model_name="convnextv2_tiny.fcmae",

N_ALGORITHMS = 32
N_OPERATORS = 6

class OperatorHead(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.heads = nn.ModuleDict({
            "output_level" : nn.Linear(n_features, 100),
            "coarse" : nn.Linear(n_features, 32),
            "fine" : nn.Linear(n_features, 100),
            "tune" : nn.Linear(n_features, 14),

            #"osc_mode" : nn.Linear(n_features, 2), DATASET has the all ratio filter maybe later we can try to learn the osc_mode
            # Envelope
            "eg_lvl_1" : nn.Linear(n_features, 100),
            "eg_lvl_2" : nn.Linear(n_features, 100),
            "eg_lvl_3" : nn.Linear(n_features, 100),
            "eg_lvl_4" : nn.Linear(n_features, 100),

            "eg_rate_1" : nn.Linear(n_features, 100),
            "eg_rate_2" : nn.Linear(n_features, 100),
            "eg_rate_3" : nn.Linear(n_features, 100),
            "eg_rate_4" : nn.Linear(n_features, 100),
        })

    def forward(self, x):
        output = {}
        for name, head in self.heads.items(): 
            output[name] = head(x)
    
        return output


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.convnext_part = timm.create_model(
            model_name="convnextv2_tiny.fcmae",
            pretrained=True,
            in_chans=1,
            num_classes=0,
        )
        n_features:int = self.convnext_part.num_features
        self.algo_head = nn.Linear(n_features, N_ALGORITHMS)
        self.feedback_head = nn.Linear(n_features, 8)
        self.operator_heads = nn.ModuleList([OperatorHead(n_features) for i in range(N_OPERATORS)])
    
    def forward(self, x):
        features = self.convnext_part(x)
        return {
                "algorithm": self.algo_head(features),
                "feedback": self.feedback_head(features),
                "operator": [head(features) for head in self.operator_heads],
        }

model = Model().to(device)
