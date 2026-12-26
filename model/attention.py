import torch 
import torch.nn as nn
from model.weight_loader import Loader
from model.norms import RMSNorm
from model.model_config import ModelConfig
from kv_cache_manager import KVCache
from torch.nn.utils.rnn import pad_sequence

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

    def forward(self, x: torch.Tensor, caches: list[KVCache | None] | None = None,
                input_lengths: list[int] | None = None) -> torch.Tensor:
        batch_size, seq_length, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape((batch_size, seq_length, self.num_attention_heads, self.head_dim))
        k = k.reshape((batch_size, seq_length, self.num_key_value_heads, self.head_dim))
        v = v.reshape((batch_size, seq_length, self.num_key_value_heads, self.head_dim))

        q = self.q_norm(q)
        k = self.k_norm(k)

        if input_lengths is None:
            input_lengths = [seq_length] * batch_size
        if len(input_lengths) != batch_size or any(n < 1 or n > seq_length for n in input_lengths):
            raise ValueError("input_lengths must contain a valid length for each batch row")
        if caches is not None and len(caches) != batch_size:
            raise ValueError("one layer cache is required per batch row")
        past_lengths = [cache.seq_length if cache is not None else 0 for cache in caches] if caches is not None else [0] * batch_size
        positions = (torch.tensor(past_lengths, device=x.device)[:, None]
                     + torch.arange(seq_length, device=x.device)[None, :])
        cos, sin = precompute_rope(self.rope_theta, max(past_lengths) + seq_length, self.head_dim)
        cos, sin = cos.to(x.device)[positions], sin.to(x.device)[positions]
        q, k = compute_rope(q, k, cos, sin)

        if caches is not None:
            keys, values = [], []
            for row, cache in enumerate(caches):
                length = input_lengths[row]
                if cache is None:
                    keys.append(k[row, :length])
                    values.append(v[row, :length])
                else:
                    cache.append(k[row, :length], v[row, :length])
                    keys.append(cache.k)
                    values.append(cache.v)
            k = pad_sequence(keys, batch_first=True)
            v = pad_sequence(values, batch_first=True)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        repeats = self.num_attention_heads // self.num_key_value_heads
        k = k.repeat_interleave(dim=1, repeats=repeats)
        v = v.repeat_interleave(dim=1, repeats=repeats)

        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)
        key_positions = torch.arange(k.shape[2], device=x.device)
        total_lengths = torch.tensor(
            [past + current for past, current in zip(past_lengths, input_lengths)], device=x.device
        )
        # Causal positions include the cached prefix; padding is never attended to.
        allowed = ((key_positions[None, None, :] <= positions[:, :, None])
                   & (key_positions[None, None, :] < total_lengths[:, None, None]))
        scores = scores.masked_fill(~allowed[:, None, :, :], float('-inf'))
        scores = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)

        out = scores @ v
        out = out.transpose(1, 2).reshape(batch_size, seq_length, self.head_dim * self.num_attention_heads)

        out = self.o_proj(out)

        return out

