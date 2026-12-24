import torch
import torch.nn as nn

from norms import RMSNorm
from weight_loader import Loader
from model_config import ModelConfig

from block import Block

class Qwen3Model(nn.Module):
    cfg: ModelConfig
    loader: Loader

    embd_tok: nn.Embedding
    layers: nn.ModuleList[Block]
    norm_final: RMSNorm

    def __init__(self, cfg: ModelConfig, loader: Loader, prefix: str):
        super().__init__()
        self.cfg = cfg
        self.loader = loader

        self.embd_tok = nn.Embedding(self.cfg["vocab_size"], self.cfg["hidden_size"], device=self.cfg["device"])
        self.layers = [Block(loader, cfg, prefix + f".layers.{idx}") for idx in range(cfg.num_hidden_layers)]
        self.norm_final = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".norm")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            x = block(x)
        
        return x


        