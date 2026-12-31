import torch
import torch.nn as nn
from model.weight_loader import Loader
from model.model_config import ModelConfig

from model.model import Qwen3Model
from kv_cache_manager import KVCacheManager

class Qwen(nn.Module):
    qwen_model: Qwen3Model
    lm_head: nn.Linear

    def __init__(self, loader: Loader, cfg: ModelConfig):
        super().__init__()
        self.qwen_model = Qwen3Model(cfg, loader, "model")
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        with torch.no_grad():
            self.lm_head.weight.copy_(loader.get_weights("lm_head.weight"))

    def forward(self, x: torch.Tensor, kv_caches: list[KVCacheManager | None] | None = None,
                input_lengths: list[int] | None = None,
                last_token_only: bool = False,
                query_offsets: list[int] | None = None,
                logits_indices: list[int] | None = None) -> torch.Tensor:
        if logits_indices is not None and (query_offsets is None or last_token_only):
            raise ValueError("logits_indices requires packed inputs and cannot combine with last_token_only")
        if logits_indices is not None and any(i < 0 or i >= x.numel() for i in logits_indices):
            raise ValueError("logits_indices must refer to positions in the packed input")
        x = self.qwen_model(x, kv_caches, input_lengths, query_offsets)
        if logits_indices is not None:
            if not logits_indices:
                return x.new_empty((0, self.lm_head.out_features))
            x = x[torch.tensor(logits_indices, dtype=torch.long, device=x.device)]
        elif last_token_only:
            # Generation needs one vocabulary projection per request, even in
            # prefill. Keep full-sequence logits as the default model API.
            if query_offsets is not None:
                x = x[torch.tensor(query_offsets[1:], device=x.device) - 1]
            elif input_lengths is None:
                x = x[:, -1, :]
            else:
                lengths = torch.tensor(input_lengths, device=x.device)
                x = x[torch.arange(x.shape[0], device=x.device), lengths - 1]
        x = self.lm_head(x)

        return x

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _ = x.shape
        x = self.qwen_model(x)
        x = self.lm_head(x)
        x = torch.argmax(x[:, -1, :], dim=-1).reshape(batch_size, 1)
        return x
