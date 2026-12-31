import dataclasses
from abc import ABC, abstractmethod
from collections import deque
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from model.qwen import Qwen
from kv_cache_manager import SharedKVCache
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
    # One timestamp per output token, for inter-token latency.
    token_times: list[float] = dataclasses.field(default_factory=list, init=False, repr=False)
    use_kv_cache: bool = False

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
    def itls(self) -> list[float]:
        """Gaps between consecutive output tokens; empty for fewer than two tokens."""
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]

    @property
    def tokens_per_second(self) -> float | None:
        """Output tokens per second from prefill start to completion, excluding queueing."""
        if self.started_time is None or self.finished_time is None:
            return None
        elapsed = self.finished_time - self.started_time
        return len(self.output_toks) / elapsed if elapsed > 0 else None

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


class Runner(ABC):
    """Shared model loading, request validation, execution, and timing lifecycle."""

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
        self.model = Qwen(loader, cfg).to(device=self.device, dtype=cfg.dtype).eval()
        self.cfg = cfg
        self.kv_cache: SharedKVCache | None = None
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
        self.waiting_queue.append(req)

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @abstractmethod
    def _prepare_inputs(self, inputs: list[list[int]]) -> torch.Tensor:
        """Build the model input tensor for the active requests."""
        raise NotImplementedError

    @abstractmethod
    def run(self) -> list[Request]:
        """Drain queued requests using the subclass's scheduling policy."""
        raise NotImplementedError

    def _finish_request(self, req: Request, finished_time: float) -> None:
        req.finished_time = finished_time

    def _reserve_cache(self) -> None:
        """Allocate the shared cache for the queued requests, or reuse it if it fits."""
        cached = [req for req in self.waiting_queue if req.use_kv_cache]
        if not cached:
            return
        slots = min(self.max_batch_size, len(cached))
        # The last generated token is never fed back after the request ends.
        max_length = max(len(req.toks) + max(req.max_tokens - 1, 0) for req in cached)
        if (self.kv_cache is None or self.kv_cache.num_slots < slots
                or self.kv_cache.max_length < max_length):
            self.kv_cache = None  # Free the old tensors before allocating.
            weight = self.model.lm_head.weight
            self.kv_cache = SharedKVCache(
                self.cfg.num_hidden_layers, slots, self.cfg.num_key_value_heads, max_length,
                self.cfg.head_dim, weight.device, weight.dtype,
            )
        self.kv_cache.release(0)

    def _evict(self, requests: list[Request]) -> list[Request]:
        """Drop finished requests, moving the last rows into the gaps they leave.

        requests[i] must own cache row i. The returned list keeps that property.
        """
        remaining = sum(not req.finished for req in requests)
        gaps = [row for row in range(remaining) if requests[row].finished]
        movers = [row for row in range(remaining, len(requests)) if not requests[row].finished]
        requests = list(requests)
        for gap, mover in zip(gaps, movers):
            requests[gap] = requests[mover]
        self.kv_cache.move(movers, gaps)
        self.kv_cache.release(remaining)
        return requests[:remaining]

    @torch.inference_mode()
    def _step(self, requests: list[Request], first_row: int = 0) -> None:
        """Generate one token per supplied request, updating timing and caches.

        Requests must all use caching or all skip it. Cached requests own
        consecutive cache rows starting at first_row.
        """
        use_kv_cache = requests[0].use_kv_cache
        inputs = [r.input_toks if not use_kv_cache or not r.output_toks else [r.output_toks[-1]]
                  for r in requests]
        input_lengths = [len(tokens) for tokens in inputs]
        token_ids = self._prepare_inputs(inputs)
        self._synchronize()
        started = perf_counter()
        for req in requests:
            if req.started_time is None:
                req.started_time = started
        last_token_logits = self.model(
            token_ids, self.kv_cache if use_kv_cache else None, first_row, input_lengths,
            last_token_only=True,
        )
        next_tokens = last_token_logits.argmax(dim=-1).tolist()
        self._synchronize()
        token_time = perf_counter()
        for tok, req in zip(next_tokens, requests):
            req.output_toks.append(tok)
            req.token_times.append(token_time)
            if req.first_token_time is None:
                req.first_token_time = token_time
            if req.finished:
                self._finish_request(req, token_time)


class StaticBatchRunner(Runner):
    """Run fixed batches, padding input rows to a common length."""

    def run(self) -> list[Request]:
        self._reserve_cache()
        completed = []
        while self.waiting_queue or self.running_queue:
            # Admit a batch only after every request in the previous one finishes.
            if not self.running_queue:
                while self.waiting_queue and len(self.running_queue) < self.max_batch_size:
                    req = self.waiting_queue.popleft()
                    if req.finished:
                        self._finish_request(req, perf_counter())
                        completed.append(req)
                    else:
                        self.running_queue.append(req)
            if not self.running_queue:
                continue

            cached = [req for req in self.running_queue if req.use_kv_cache]
            uncached = [req for req in self.running_queue if not req.use_kv_cache]
            for batch in (cached, uncached):
                if batch:
                    self._step(batch)
                    completed.extend(req for req in batch if req.finished)
            if cached:
                cached = self._evict(cached)
            self.running_queue = deque(cached + [req for req in uncached if not req.finished])
        return completed

    def _prepare_inputs(self, inputs: list[list[int]]) -> torch.Tensor:
        # Decode batches have one token per row: create one tensor instead of
        # allocating a tensor per request and then copying them into padding.
        if all(len(tokens) == len(inputs[0]) for tokens in inputs):
            return torch.tensor(inputs, dtype=torch.long, device=self.device)
        return pad_sequence(
            [torch.tensor(tokens, dtype=torch.long, device=self.device) for tokens in inputs],
            batch_first=True, padding_value=self.pad_token_id,
        )


class ContinuousBatchRunner(StaticBatchRunner):
    """Refill free slots every iteration: prefill newcomers, then decode the rest.

    Each group is a separate dense forward. Newcomers get their first token from
    prefill and join the decode batch on the next iteration.
    """

    def add(self, req: Request) -> None:
        super().add(req)
        req.use_kv_cache = True

    def run(self) -> list[Request]:
        self._reserve_cache()
        completed = []
        while self.waiting_queue or self.running_queue:
            decoding = list(self.running_queue)
            prefilling = []
            while self.waiting_queue and len(self.running_queue) < self.max_batch_size:
                req = self.waiting_queue.popleft()
                if req.finished:
                    self._finish_request(req, perf_counter())
                    completed.append(req)
                    continue
                self.running_queue.append(req)
                prefilling.append(req)

            # Active requests own rows 0..n-1; newcomers take the rows after them.
            for batch, first_row in ((prefilling, len(decoding)), (decoding, 0)):
                if batch:
                    self._step(batch, first_row)
                    completed.extend(req for req in batch if req.finished)
            if self.running_queue:
                self.running_queue = deque(self._evict(list(self.running_queue)))
        return completed


class SequentialRunner(Runner):
    """Finish one request before admitting the next, without input padding.

    Shares validation, token execution, synchronization, and timing helpers.
    max_batch_size is accepted for interface compatibility; concurrency is always 1.
    """

    def __init__(self, max_batch_size: int, cfg_path: str, loader_path: str,
                 device: str = "cpu", pad_token_id: int = 0):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        super().__init__(1, cfg_path, loader_path, device, pad_token_id)

    def run(self) -> list[Request]:
        self._reserve_cache()
        completed = []
        while self.waiting_queue or self.running_queue:
            if not self.running_queue:
                self.running_queue.append(self.waiting_queue.popleft())
            req = self.running_queue[0]

            # Finish this entire request before taking another from the queue.
            while not req.finished:
                self._step([req])
            if req.finished_time is None:  # Zero-token request.
                self._finish_request(req, perf_counter())
            completed.append(req)
            self.running_queue.popleft()
            if req.use_kv_cache:
                self.kv_cache.release(0)
        return completed

    def _prepare_inputs(self, inputs: list[list[int]]) -> torch.Tensor:
        # A single unpadded row, containing the full sequence or latest cached token.
        return torch.tensor(inputs, dtype=torch.long, device=self.device)
