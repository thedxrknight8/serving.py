from itertools import count
from pathlib import Path
import random
from time import perf_counter

from transformers import AutoTokenizer

from batching import ContinuousBatchRunner, Request, Runner, SequentialRunner, StaticBatchRunner
from kv_cache_manager import KVCacheManager


_ROOT = Path(__file__).resolve().parent


def resolve_max_tokens(max_tokens: int | None = None,
                       random_max_tokens: int | None = None,
                       rng: random.Random | None = None) -> int:
    """Choose a positive random limit, or keep an explicit nonnegative limit.

    Default random limits are 1..32. An explicit random_max_tokens is exclusive.
    """
    if max_tokens is not None:
        if random_max_tokens is not None:
            raise ValueError("specify only one of max_tokens and random_max_tokens")
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        return max_tokens
    upper = 33 if random_max_tokens is None else random_max_tokens
    if upper < 2:
        raise ValueError("random_max_tokens must be at least 2 (exclusive upper bound)")
    return (rng if rng is not None else random).randrange(1, upper)


class Engine:
    """Synchronous greedy generation using static, sequential, or continuous scheduling."""

    def __init__(self, max_batch_size: int = 4,
                 cfg_path: str = str(_ROOT / "config/config.json"),
                 loader_path: str = str(_ROOT / "config/model.safetensors"),
                 model_name: str = "Qwen/Qwen3-0.6B", device: str = "cpu",
                 runner_type: str = "static"):
        runner_classes = {
            "static": StaticBatchRunner,
            "sequential": SequentialRunner,
            "naive": SequentialRunner,
            "continuous": ContinuousBatchRunner,
        }
        if runner_type not in runner_classes:
            raise ValueError("runner_type must be static, sequential (naive), or continuous")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        runner_class = runner_classes[runner_type]
        self.runner: Runner = runner_class(
            max_batch_size, cfg_path, loader_path, device=device,
            pad_token_id=pad_token_id if pad_token_id is not None else 0,
        )
        self._request_ids = count()

    def add_request(self, prompt: str | list[int], max_tokens: int | None = None,
                    use_kv_cache: bool = True, *,
                    random_max_tokens: int | None = None) -> Request:
        arrived_time = perf_counter()
        max_tokens = resolve_max_tokens(max_tokens, random_max_tokens)
        if isinstance(self.runner, ContinuousBatchRunner) and not use_kv_cache:
            raise ValueError("continuous batching requires KV caching")
        toks = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        eos_token_ids = set(self.runner.eos_token_ids)
        if self.tokenizer.eos_token_id is not None:
            eos_token_ids.add(self.tokenizer.eos_token_id)
        req = Request(next(self._request_ids), toks, [], max_tokens,
                      eos_token_ids, arrived_time=arrived_time,
                      kv_cache=KVCacheManager() if use_kv_cache else None)
        self.runner.add(req)
        return req

    def run(self) -> list[Request]:
        """Drain queued requests and return them in submission order."""
        return sorted(self.runner.run(), key=lambda req: req.request_id)

    def generate(self, prompts: list[str] | list[list[int]], max_tokens: int | None = None,
                 use_kv_cache: bool = True, *,
                 random_max_tokens: int | None = None) -> list[Request]:
        """Queue prompts, drain the runner, and return these requests in input order."""
        requests = [self.add_request(prompt, max_tokens, use_kv_cache,
                                     random_max_tokens=random_max_tokens) for prompt in prompts]
        self.run()
        return requests

    def decode(self, request: Request) -> str:
        return self.tokenizer.decode(request.output_toks, skip_special_tokens=True)
