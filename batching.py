import dataclasses
from collections import deque
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from model.qwen import Qwen
from kv_cache_manager import KVCacheManager
from model.weight_loader import Loader
from model.model_config import ModelConfig


@dataclasses.dataclass
class Request:
    request_id: int
    toks: list[int]
    output_toks: list[int]
    max_tokens: int
    eos_token_ids: set[int]
    # Monotonic timestamps, in seconds (not wall-clock dates).
    arrived_time: float = dataclasses.field(default_factory=perf_counter)
    started_time: float | None = None
    first_token_time: float | None = None
    finished_time: float | None = None
    kv_cache: KVCacheManager | None = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def seq_length(self) -> int:
        return len(self.toks) + len(self.output_toks)

    @property
    def input_toks(self) -> list[int]:
        return self.toks + self.output_toks

    @property
    def finished(self) -> bool:
        return len(self.output_toks) >= self.max_tokens or (
            bool(self.output_toks) and self.output_toks[-1] in self.eos_token_ids
        )

    @property
    def ttft(self) -> float | None:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrived_time

    @property
    def prefill_time(self) -> float | None:
        if self.first_token_time is None or self.started_time is None:
            return None
        return self.first_token_time - self.started_time

    @property
    def tpot(self) -> float | None:
        if self.finished_time is None or self.first_token_time is None or len(self.output_toks) < 2:
            return None
        return (self.finished_time - self.first_token_time) / (len(self.output_toks) - 1)

    @property
    def queue_time(self) -> float | None:
        if self.started_time is None:
            return None
        return self.started_time - self.arrived_time

    @property
    def latency(self) -> float | None:
        if self.finished_time is None:
            return None
        return self.finished_time - self.arrived_time


class StaticBatchRunner:
    def __init__(self, max_batch_size: int, cfg_path: str, loader_path: str,
                 device: str = "cpu", pad_token_id: int = 0):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        self.max_batch_size = max_batch_size
        self.device = torch.device(device)
        self.pad_token_id = pad_token_id
        # Construct consistently on CPU, then move all parameters and buffers.
        cfg = ModelConfig.load_config_from_path(cfg_path)
        loader = Loader(loader_path, device="cpu")
        self.model = Qwen(loader, cfg).to(device=self.device, dtype=torch.float32).eval()
        self.eos_token_ids = {cfg.eos_token_id}
        self.waiting_queue: deque[Request] = deque()
        self.running_queue: deque[Request] = deque()

    def add(self, req: Request) -> None:
        if not req.toks:
            raise ValueError("requests must contain at least one input token")
        if req.max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        if req.output_toks or req.started_time is not None or req.finished_time is not None:
            raise ValueError("only fresh requests can be queued")
        if any(queued is req for queued in (*self.waiting_queue, *self.running_queue)):
            raise ValueError("request is already queued")
        if req.kv_cache is not None and req.kv_cache.layers:
            raise ValueError("a fresh request must have an empty KV cache")
        self.waiting_queue.append(req)

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def run(self) -> list[Request]:
        completed = []
        while self.waiting_queue or self.running_queue:
            # Admit a new batch only once every request in the old one is done.
            if not self.running_queue:
                while self.waiting_queue and len(self.running_queue) < self.max_batch_size:
                    req = self.waiting_queue.popleft()
                    if req.finished:  # A zero-token request needs no forward pass.
                        req.finished_time = perf_counter()
                        completed.append(req)
                    else:
                        self.running_queue.append(req)
            if not self.running_queue:
                continue

            inputs = [r.input_toks if r.kv_cache is None or not r.output_toks else [r.output_toks[-1]]
                      for r in self.running_queue]
            input_lengths = [len(tokens) for tokens in inputs]
            token_ids = pad_sequence(
                [torch.tensor(tokens, dtype=torch.long, device=self.device)
                 for tokens in inputs],
                batch_first=True, padding_value=self.pad_token_id,
            )
            self._synchronize()
            started = perf_counter()
            for req in self.running_queue:
                if req.started_time is None:
                    req.started_time = started
            logits = self.model(token_ids, [r.kv_cache for r in self.running_queue], input_lengths)
            lengths = torch.tensor(input_lengths,
                                   dtype=torch.long, device=self.device)
            last_token_logits = logits[
                torch.arange(logits.shape[0], device=self.device), lengths - 1, :
            ]
            next_tokens = last_token_logits.argmax(dim=-1).tolist()
            self._synchronize()
            token_time = perf_counter()

            remaining = deque()
            for tok, req in zip(next_tokens, self.running_queue):
                req.output_toks.append(tok)
                if req.first_token_time is None:
                    req.first_token_time = token_time
                if req.finished:
                    req.finished_time = token_time
                    if req.kv_cache is not None:
                        req.kv_cache.clear()
                    completed.append(req)
                else:
                    remaining.append(req)
            self.running_queue = remaining
        return completed
