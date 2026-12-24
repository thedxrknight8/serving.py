import torch
import torch.nn as nn

from model.norms import RMSNorm
from model.weight_loader import Loader
from model.model_config import ModelConfig

from model.block import Block

class Qwen3Model(nn.Module):
    cfg: ModelConfig
    loader: Loader

    embd_tok: nn.Embedding
    layers: nn.ModuleList
    norm_final: RMSNorm

    def __init__(self, cfg: ModelConfig, loader: Loader, prefix: str):
        super().__init__()
        self.cfg = cfg
        self.loader = loader

        self.embd_tok = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size, device=self.cfg.device)
        self.layers = nn.ModuleList([Block(loader, cfg, prefix + f".layers.{idx}") for idx in range(28)])
        self.norm_final = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".norm")

        with torch.no_grad():
            self.embd_tok.weight.copy_(loader.get_weights(prefix + ".embed_tokens.weight"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embd_tok(x)
        for block in self.layers:
            x = block(x)
        
        return self.norm_final(x)


        