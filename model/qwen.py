import torch
import torch.nn as nn
from model.weight_loader import Loader
from model.model_config import ModelConfig

from model.model import Qwen3Model
from kv_cache_manager import SharedKVCache

class Qwen(nn.Module):
    qwen_model: Qwen3Model
    lm_head: nn.Linear

    def __init__(self, loader: Loader, cfg: ModelConfig):
        super().__init__()
        self.qwen_model = Qwen3Model(cfg, loader, "model")
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        with torch.no_grad():
            self.lm_head.weight.copy_(loader.get_weights("lm_head.weight"))

    def forward(self, x: torch.Tensor, kv_cache: SharedKVCache | None = None, first_row: int = 0,
                input_lengths: list[int] | None = None,
                last_token_only: bool = False) -> torch.Tensor:
        x = self.qwen_model(x, kv_cache, first_row, input_lengths)
        if last_token_only:
            # Generation needs one vocabulary projection per request, even in
            # prefill. Keep full-sequence logits as the default model API.
            if input_lengths is None:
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
