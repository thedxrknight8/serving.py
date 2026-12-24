import torch
import torch.nn as nn
from model.weight_loader import Loader
from model.model_config import ModelConfig

from model.model import Qwen3Model

class Qwen(nn.Module):
    model: Qwen3Model
    lm_head: nn.Linear

    def __init__(self, loader: Loader, cfg: ModelConfig):
        self.model = Qwen3Model(cfg, loader, "model")
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, device=cfg.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model(x)
        x = self.lm_head(x)

        return x

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model(x)
        x = self.lm_head(x)

        x = torch.argmax(x[:, -1, :], dim=-1)
        return x
