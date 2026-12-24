import torch
import torch.nn as nn
from model.weight_loader import Loader

class RMSNorm(nn.Module):
    rms_norm_weights: torch.Tensor
    rms_norm_eps: float

    def __init__(self, loader: Loader, rms_norm_eps: float, prefix: str):
        super().__init__()
        weight_access_prefix = prefix + ".weight"
        self.rms_norm_eps = rms_norm_eps

        self.register_buffer("rms_norm_weights", loader.get_weights(weight_access_prefix))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(dtype=torch.float32)
        rms_norm = ((x ** 2).mean(dim=-1, keepdim=True) + self.rms_norm_eps).sqrt()
        return (x * self.rms_norm_weights / rms_norm).to(dtype=input_dtype)
