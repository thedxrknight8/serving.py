"""One preallocated key/value cache shared by every slot in a runner."""

import torch


class SharedKVCache:
    """Per-layer K/V tensors of shape (slots, num_key_value_heads, max_length, head_dim).

    Each active request owns one row. Runners keep active rows contiguous, so a
    batch reads its cached K/V as a slice, without padding or joining requests.
    """

    def __init__(self, num_layers: int, num_slots: int, num_heads: int, max_length: int,
                 head_dim: int, device: torch.device, dtype: torch.dtype):
        self.num_slots = num_slots
        self.max_length = max_length
        shape = (num_slots, num_heads, max_length, head_dim)
        # Zeros, not empty: masked positions must still hold finite values.
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.lengths = [0] * num_slots

    def update(self, layer_id: int, rows: slice, k: torch.Tensor, v: torch.Tensor,
               positions: torch.Tensor, key_length: int, prefill: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new (batch, sequence, heads, head_dim) K/V; return views up to key_length.

        Padded inputs also write past a row's length. Those entries are masked,
        then overwritten by the row's next tokens.
        """
        cached_k, cached_v = self.k[layer_id][rows], self.v[layer_id][rows]
        if prefill:
            cached_k[:, :, :k.shape[1]] = k.transpose(1, 2)
            cached_v[:, :, :v.shape[1]] = v.transpose(1, 2)
        else:
            batch = torch.arange(k.shape[0], device=k.device)[:, None]
            cached_k[batch, :, positions] = k
            cached_v[batch, :, positions] = v
        return cached_k[:, :, :key_length], cached_v[:, :, :key_length]

    def move(self, sources: list[int], destinations: list[int]) -> None:
        """Copy cached rows into free rows. The two lists must not overlap."""
        if not sources:
            return
        length = max(self.lengths[row] for row in sources)
        src = torch.tensor(sources, device=self.k[0].device)
        dst = torch.tensor(destinations, device=self.k[0].device)
        for cached in (*self.k, *self.v):
            cached[dst, :, :length] = cached[src, :, :length]
        for source, destination in zip(sources, destinations):
            self.lengths[destination] = self.lengths[source]

    def release(self, first_row: int) -> None:
        """Mark first_row and every row after it as empty."""
        self.lengths[first_row:] = [0] * (self.num_slots - first_row)
