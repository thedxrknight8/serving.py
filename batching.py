import dataclasses
from collections import deque
from model.qwen import Qwen
from model.weight_loader import Loader
from model.model_config import ModelConfig
import torch
from torch.nn.utils.rnn import pad_sequence

@dataclasses.dataclass
class Request: 
    request_id: int
    toks: list[int]
    output_toks: list[int]
    max_tokens: int
    eos_token_ids: set

    @property
    def seq_length(self) -> int:
        return len(self.toks) + len(self.output_toks)

    @property
    def input_toks(self) -> list:
        return self.toks + self.output_toks

    @property
    def finished(self) -> bool:
        return len(self.output_toks) >= self.max_tokens or (len(self.output_toks) >= 1 and self.output_toks[-1] in self.eos_token_ids)

class StaticBatchRunner:
    model: Qwen
    waiting_queue: deque
    running_queue: deque
    max_batch_size: int

    def __init__(self, max_batch_size: int, cfg_path: str, loader_path: str):
        self.max_batch_size = max_batch_size
        cfg = ModelConfig.load_config_from_path(cfg_path)
        loader = Loader(loader_path, device="mps")

        self.waiting_queue = deque()
        self.running_queue = deque()

        self.model = Qwen(loader, cfg)

    def add(self, req: Request) -> None:
        self.waiting_queue.append(req)

    def run(self) -> None:
        while self.waiting_queue or self.running_queue:
            if not self.running_queue:
                while self.waiting_queue and len(self.running_queue) < self.max_batch_size:
                    self.running_queue.append(self.waiting_queue.popleft())

            token_ids = [torch.Tensor(r.input_toks) for r in self.running_queue]
            token_ids = pad_sequence(token_ids, batch_first=True, padding_side="right")

            logits = self.model(token_ids)

            lengths = torch.Tensor([r.seq_length for r in self.running_queue])
            last_token_logits = logits[
                torch.arange(logits.shape[0], dtype=torch.Long),
                lengths - 1,
                :
            ]

            next_token = last_token_logits.argmax(dim=-1)

            for tok, req in zip(list(next_token), self.running_queue):
                req.output_toks.append(tok)
                if req.finished:
                    self.running_queue.remove(req)

            
