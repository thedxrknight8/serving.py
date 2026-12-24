import torch
import torch.nn as nn

from mlp import MLP
from attention import GroupedQueryAttention
from norms import RMSNorm
from weight_loader import Loader
from model_config import ModelConfig

class Block(nn.Module):
    attention: GroupedQueryAttention
    mlp: MLP
    post_attention_norm: RMSNorm
    pre_attention_norm: RMSNorm

    def __init__(self, loader: Loader, cfg: ModelConfig, prefix: str):
        self.attention = GroupedQueryAttention(cfg, loader, prefix + ".self_attn")
        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size)
        self.post_attention_norm = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".post_attention_layer_norm")
        self.pre_attention_norm = RMSNorm(loader, cfg.rms_norm_eps, prefix + ".input_layernorm")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre_attention_norm(x)
        x = self.attention(x)
        x = self.mlp(x)
        x = self.pre_attention_norm(x)
        return x
    