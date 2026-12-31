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
                input_lengths: list[int] | None = None,
                query_offsets: list[int] | None = None) -> torch.Tensor:
        if query_offsets is not None:
            if (x.ndim != 1 or len(query_offsets) < 2 or query_offsets[0] != 0
                    or query_offsets[-1] != x.numel()
                    or any(a >= b for a, b in zip(query_offsets, query_offsets[1:]))):
                raise ValueError("packed inputs need strictly increasing offsets spanning the token vector")
            if input_lengths is not None:
                raise ValueError("use query_offsets instead of input_lengths for packed inputs")
            if kv_caches is not None and len(kv_caches) != len(query_offsets) - 1:
                raise ValueError("one KV cache manager is required per packed request")
        elif x.ndim != 2:
            raise ValueError("flat token inputs require query_offsets")
        x = self.embd_tok(x)
        for layer_id, block in enumerate(self.layers):
            caches = [manager.get(layer_id) if manager is not None else None for manager in kv_caches] if kv_caches is not None else None
            x = block(x, caches, input_lengths, query_offsets)

        return self.norm_final(x)



