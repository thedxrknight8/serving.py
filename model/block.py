import torch
import torch.nn as nn

from model.mlp import MLP
from model.attention import GroupedQueryAttention
from model.norms import RMSNorm
from model.weight_loader import Loader
from model.model_config import ModelConfig
from kv_cache_manager import KVCache

class Block(nn.Module):
    attention: GroupedQueryAttention
    mlp: MLP
    post_attention_norm: RMSNorm
    pre_attention_norm: RMSNorm

    def __init__(self, loader: Loader, cfg: ModelConfig, prefix: str):
        super().__init__()
        self.attention = GroupedQueryAttention(cfg, loader, prefix + ".self_attn")
        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size, loader, prefix + ".mlp")
        self.post_attention_norm = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".post_attention_layernorm")
        self.pre_attention_norm = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".input_layernorm")

    def forward(self, x: torch.Tensor, caches: list[KVCache | None] | None = None,
                input_lengths: list[int] | None = None,
                query_offsets: list[int] | None = None) -> torch.Tensor:
        x = x + self.attention(self.pre_attention_norm(x), caches, input_lengths, query_offsets)
        x = x + self.mlp(self.post_attention_norm(x))

        return x


