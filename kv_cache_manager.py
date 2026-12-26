"""Request-owned, layer-specific caches of rotated keys and values."""

from dataclasses import dataclass, field

import torch


@dataclass
class KVCache:
    # Shape: (sequence_length, num_key_value_heads, head_dim); no padding.
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None

    @property
    def seq_length(self) -> int:
        return 0 if self.k is None else self.k.shape[0]

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        if k.shape != v.shape or k.ndim != 3:
            raise ValueError("keys and values must have matching (sequence, heads, dim) shapes")
        if self.k is None:
            # Own the storage, rather than keeping the entire padded batch alive.
            self.k, self.v = k.detach().clone(), v.detach().clone()
        else:
            self.k = torch.cat((self.k, k.detach()), dim=0)
            self.v = torch.cat((self.v, v.detach()), dim=0)


@dataclass
class KVCacheManager:
    # Every attention layer needs its own K/V pair.
    layers: dict[int, KVCache] = field(default_factory=dict)

    def get(self, layer_id: int) -> KVCache:
        if layer_id not in self.layers:
            self.layers[layer_id] = KVCache()
        return self.layers[layer_id]

    def clear(self) -> None:
        self.layers.clear()
