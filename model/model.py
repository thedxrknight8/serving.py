from functools import partial

import torch
import torch.nn as nn

from model.norms import RMSNorm
from model.weight_loader import Loader
from model.model_config import ModelConfig

from model.attention import precompute_rope
from model.block import Block
from kv_cache_manager import SharedKVCache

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
        cos, sin = precompute_rope(cfg.rope_theta, cfg.max_position_embeddings, cfg.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        with torch.no_grad():
            self.embd_tok.weight.copy_(loader.get_weights(prefix + ".embed_tokens.weight"))

    def forward(self, x: torch.Tensor, kv_cache: SharedKVCache | None = None, first_row: int = 0,
                input_lengths: list[int] | None = None) -> torch.Tensor:
        """Run token rows; with a cache, row i continues cache row first_row + i."""
        batch_size, seq_length = x.shape
        if input_lengths is None:
            input_lengths = [seq_length] * batch_size
        if len(input_lengths) != batch_size or any(n < 1 or n > seq_length for n in input_lengths):
            raise ValueError("input_lengths must contain a valid length for each batch row")
        rows = slice(first_row, first_row + batch_size)
        past_lengths = [0] * batch_size
        if kv_cache is not None:
            if rows.stop > kv_cache.num_slots:
                raise ValueError("batch does not fit in the KV cache slots")
            past_lengths = kv_cache.lengths[rows]
            if max(past_lengths) + seq_length > kv_cache.max_length:
                raise ValueError("KV cache capacity exceeded")
        total_lengths = [past + current for past, current in zip(past_lengths, input_lengths)]
        key_length = max(total_lengths)

        # Positions, rotary values, and the mask are the same in every layer.
        positions = (torch.tensor(past_lengths, device=x.device)[:, None]
                     + torch.arange(seq_length, device=x.device)[None, :])
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]
        key_positions = torch.arange(key_length, device=x.device)
        # Causal positions include the cached prefix; padding is never attended to.
        mask = ((key_positions[None, None, :] <= positions[:, :, None])
                & (key_positions[None, None, :] < torch.tensor(total_lengths, device=x.device)[:, None, None]))

        x = self.embd_tok(x)
        for layer_id, block in enumerate(self.layers):
            update_cache = None
            if kv_cache is not None:
                update_cache = partial(kv_cache.update, layer_id, rows, positions=positions,
                                       key_length=key_length, prefill=not any(past_lengths))
            x = block(x, cos, sin, mask, update_cache)
        if kv_cache is not None:
            kv_cache.lengths[rows] = total_lengths

        return self.norm_final(x)
