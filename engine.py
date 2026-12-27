from itertools import count
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from batching import Request, Runner, SequentialRunner, StaticBatchRunner
from kv_cache_manager import KVCacheManager


_ROOT = Path(__file__).resolve().parent


class Engine:
    """Synchronous greedy generation using static or sequential scheduling."""

    def __init__(self, max_batch_size: int = 4,
                 cfg_path: str = str(_ROOT / "config/config.json"),
                 loader_path: str = str(_ROOT / "config/model.safetensors"),
                 model_name: str = "Qwen/Qwen3-0.6B", device: str = "cpu",
                 runner_type: str = "static"):
        if runner_type not in ("static", "sequential"):
            raise ValueError("runner_type must be static or sequential")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        runner_class = StaticBatchRunner if runner_type == "static" else SequentialRunner
        self.runner: Runner = runner_class(
            max_batch_size, cfg_path, loader_path, device=device,
            pad_token_id=pad_token_id if pad_token_id is not None else 0,
        )
        self._request_ids = count()

    def add_request(self, prompt: str, max_tokens: int = 128,
                    use_kv_cache: bool = True) -> Request:
        arrived_time = perf_counter()
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        toks = self.tokenizer.encode(prompt)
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

    def generate(self, prompts: list[str], max_tokens: int = 128,
                 use_kv_cache: bool = True) -> list[Request]:
        """Queue prompts, drain the runner, and return these requests in input order."""
        requests = [self.add_request(prompt, max_tokens, use_kv_cache) for prompt in prompts]
        self.run()
        return requests

    def decode(self, request: Request) -> str:
        return self.tokenizer.decode(request.output_toks, skip_special_tokens=True)
