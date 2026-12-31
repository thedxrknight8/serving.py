from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.weight_loader import Loader
from model.norms import RMSNorm
from model.model_config import ModelConfig

def precompute_rope(rope_theta: int, seq_length: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    # compute the angles for each position, pair
    # based on the position

    num_pairs = head_dim // 2

    inv_freqs = 1.0 / (
        rope_theta ** (torch.arange(num_pairs).float() / num_pairs)
    )

    positions = torch.arange(seq_length).float()

    angles = torch.outer(positions, inv_freqs)
    angles = torch.cat((angles, angles), dim=-1)

    return angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2

    x1 = x[..., :half]
    x2 = x[..., half:]

    return torch.cat((-x2, x1), dim=-1)

def compute_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.to(device=q.device, dtype=q.dtype)
    sin = sin.to(device=q.device, dtype=q.dtype)
    q_rotated = q * cos + rotate_half(q) * sin
    k_rotated = k * cos + rotate_half(k) * sin

    return q_rotated, k_rotated

class GroupedQueryAttention(nn.Module):
    head_dim: int
    num_attention_heads: int
    num_key_value_heads: int
    rope_theta: int
    hidden_size: int
    rms_norm_eps: float

    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear

    q_norm: RMSNorm
    k_norm: RMSNorm

    def __init__(self, cfg: ModelConfig, loader: Loader, prefix: str):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.num_attention_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.rope_theta = cfg.rope_theta
        self.hidden_size = cfg.hidden_size
        self.rms_norm_eps = cfg.rms_norm_eps
        self.dtype = cfg.dtype

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size * 2, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)

        self.q_norm = RMSNorm(loader, self.rms_norm_eps, prefix + ".q_norm")
        self.k_norm = RMSNorm(loader, self.rms_norm_eps, prefix + ".k_norm")
        
        with torch.no_grad():
            self.q_proj.weight.copy_(loader.get_weights(prefix + ".q_proj.weight"))
            self.k_proj.weight.copy_(loader.get_weights(prefix + ".k_proj.weight"))
            self.v_proj.weight.copy_(loader.get_weights(prefix + ".v_proj.weight"))
            self.o_proj.weight.copy_(loader.get_weights(prefix + ".o_proj.weight"))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor,
                update_cache: Callable | None = None) -> torch.Tensor:
        """Attend with rotary values and a (batch, sequence, keys) mask shared by all layers."""
        batch_size, seq_length, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape((batch_size, seq_length, self.num_attention_heads, self.head_dim))
        k = k.reshape((batch_size, seq_length, self.num_key_value_heads, self.head_dim))
        v = v.reshape((batch_size, seq_length, self.num_key_value_heads, self.head_dim))

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = compute_rope(q, k, cos, sin)

        if update_cache is not None:
            k, v = update_cache(k, v)
        else:
            k, v = k.transpose(1, 2), v.transpose(1, 2)

        # Query heads that share a K/V head become extra queries on that head,
        # so K/V never need to be repeated to match the number of query heads.
        repeats = self.num_attention_heads // self.num_key_value_heads
        q = q.transpose(1, 2).reshape(batch_size, self.num_key_value_heads, repeats * seq_length, self.head_dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.repeat(1, repeats, 1)[:, None])
        out = out.reshape(batch_size, self.num_attention_heads, seq_length, self.head_dim)
        out = out.transpose(1, 2).reshape(batch_size, seq_length, self.head_dim * self.num_attention_heads)

        return self.o_proj(out)
