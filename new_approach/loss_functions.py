import torch
from torch import nn
import torch.nn.functional as F

# TODO add a ORDINAL loss function so we can use that on some parameters 

# inspired from https://github.com/carlomarxdk/cdw-cross-entropy-loss/blob/main/cdw_cross_entropy_loss.py
# source: https://arxiv.org/abs/2412.01246
# class distance weighted cross entropy loss
class CDWCrossEntropy(nn.Module):
    def __init__(self, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        self.epsilon = 1e-8

    def forward(self, predictions, targets):
        probs = F.softmax(predictions, dim=-1)

        num_classes = predictions.size(-1) 
        class_indices = torch.arange(num_classes, device=predictions.device)

        # |i - c|^α 
        abs_distance = torch.abs(class_indices.unsqueeze(0) - targets.unsqueeze(1))
        weights = torch.pow(abs_distance.float(), self.alpha)
        
        loss = -torch.sum(torch.log(1 - probs + self.epsilon) * weights, dim=-1)
        return loss.mean()
    

