import torch
import torch.nn as nn
from model.weight_loader import Loader

class RMSNorm(nn.Module):
    weights: torch.Tensor
    rms_norm_eps: float

    def __init__(self, loader: Loader, rms_norm_eps: float, prefix: str):
        super().__init__()
        weight_access_prefix = prefix + ".weight"
        if weight_access_prefix in loader.get_keys():
            self.weights = loader.get_weights(weight_access_prefix)
        self.rms_norm_eps = rms_norm_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms_norm = ((x ** 2).mean(dim=-1, keepdim=True) + self.rms_norm_eps).sqrt()
        return x * self.weights / rms_norm

    def __call__(self, x: torch.Tensor):
        return self.forward(x)
