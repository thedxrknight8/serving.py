import torch
import torch.nn as nn
from safetensors.torch import load_file

class Loader:
    file_path: str = None
    model_weights: dict = None

    def __init__(self, file_path: str, device: str = "cpu"):
        self.file_path = file_path
        self.model_weights = load_file(self.file_path, device=device)

    def get_weights(self, name: str) -> torch.Tensor:
        return self.model_weights[name]

    def get_keys(self) -> list:
        return list(self.model_weights.keys())