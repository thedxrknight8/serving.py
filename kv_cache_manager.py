"""Request-owned, layer-specific caches of rotated keys and values."""

from dataclasses import dataclass, field

import torch


@dataclass
class KVCache:
    # Storage is (capacity, num_key_value_heads, head_dim); k/v expose only
    # the populated prefix, so unused positions never enter attention.
    max_length: int | None = None
    _k_storage: torch.Tensor | None = field(default=None, init=False, repr=False)
    _v_storage: torch.Tensor | None = field(default=None, init=False, repr=False)
    _seq_length: int = field(default=0, init=False)

    @property
    def k(self) -> torch.Tensor | None:
        return None if self._k_storage is None else self._k_storage[:self._seq_length]

    @property
    def v(self) -> torch.Tensor | None:
        return None if self._v_storage is None else self._v_storage[:self._seq_length]

    @property
    def seq_length(self) -> int:
        return self._seq_length

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        if k.shape != v.shape or k.ndim != 3 or k.shape[0] == 0:
            raise ValueError("keys and values must have matching nonempty (sequence, heads, dim) shapes")
        required = self._seq_length + k.shape[0]
        if self.max_length is not None and required > self.max_length:
            raise ValueError("KV cache capacity exceeded")

        if self._k_storage is None:
            # The request capacity is known before prefill. The first append
            # tells us the K/V device, dtype, and head dimensions.
            capacity = self.max_length if self.max_length is not None else max(required, 16)
            shape = (capacity, *k.shape[1:])
            self._k_storage = torch.empty(shape, device=k.device, dtype=k.dtype)
            self._v_storage = torch.empty(shape, device=v.device, dtype=v.dtype)
        else:
            if (k.shape[1:] != self._k_storage.shape[1:] or v.shape[1:] != self._v_storage.shape[1:]
                    or k.device != self._k_storage.device or v.device != self._v_storage.device
                    or k.dtype != self._k_storage.dtype or v.dtype != self._v_storage.dtype):
                raise ValueError("new keys and values must match the existing cache")
            if required > self._k_storage.shape[0]:
                # Standalone caches without a known request limit grow rarely;
                # runner-owned caches have a fixed maximum and never reach here.
                capacity = max(required, 2 * self._k_storage.shape[0])
                new_k = torch.empty((capacity, *k.shape[1:]), device=k.device, dtype=k.dtype)
                new_v = torch.empty((capacity, *v.shape[1:]), device=v.device, dtype=v.dtype)
                with torch.no_grad():
                    new_k[:self._seq_length].copy_(self._k_storage[:self._seq_length])
                    new_v[:self._seq_length].copy_(self._v_storage[:self._seq_length])
                self._k_storage, self._v_storage = new_k, new_v

        with torch.no_grad():
            self._k_storage[self._seq_length:required].copy_(k)
            self._v_storage[self._seq_length:required].copy_(v)
        self._seq_length = required


@dataclass
class KVCacheManager:
    # Every attention layer needs its own K/V pair. The runner sets max_length
    # from the request's prompt length and output limit before generation.
    max_length: int | None = None
    layers: dict[int, KVCache] = field(default_factory=dict)

    def get(self, layer_id: int) -> KVCache:
        if layer_id not in self.layers:
            self.layers[layer_id] = KVCache(max_length=self.max_length)
        return self.layers[layer_id]

    def clear(self) -> None:
        self.layers.clear()
