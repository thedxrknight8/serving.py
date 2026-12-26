import torch
import torch.nn as nn

from model.norms import RMSNorm
from model.weight_loader import Loader
from model.model_config import ModelConfig

from model.block import Block
from kv_cache_manager import KVCacheManager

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
        self.layers = nn.ModuleList([Block(loader, cfg, prefix + f".layers.{idx}") for idx in range(cfg.num_hidden_layers)])
        self.norm_final = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".norm")

        with torch.no_grad():
            self.embd_tok.weight.copy_(loader.get_weights(prefix + ".embed_tokens.weight"))

    def forward(self, x: torch.Tensor, kv_caches: list[KVCacheManager | None] | None = None,
                input_lengths: list[int] | None = None) -> torch.Tensor:
        x = self.embd_tok(x)
        for layer_id, block in enumerate(self.layers):
            caches = [manager.get(layer_id) if manager is not None else None for manager in kv_caches] if kv_caches is not None else None
            x = block(x, caches, input_lengths)
        
        return self.norm_final(x)


        