# serving.py

## Static batching

Place the Qwen3-0.6B weights at `config/model.safetensors` (the model config is
included). The engine loads the `Qwen/Qwen3-0.6B` tokenizer via Transformers.
The Python environment needs `torch`, `transformers`, and `safetensors`.

```python
from engine import Engine

engine = Engine(max_batch_size=4, device="cpu")  # Also accepts "mps" or "cuda".
requests = engine.generate(["Hello!", "What is a tokenizer?"], max_tokens=32)
for request in requests:
    print(engine.decode(request))
    print(request.ttft, request.prefill_time, request.tpot, request.latency)
```

For manual queueing, call `engine.add_request(prompt, max_tokens=32)` and then
`engine.run()`. Requests are returned in submission order. Generation is greedy,
uses raw prompts (no chat template), and admits the next batch only after all
requests in the current batch finish. Finished requests stop consuming model
work; their slots are not refilled during that batch. Empty token sequences are
rejected. A zero-token request completes without running the model.

Omitting `max_tokens` in `engine.add_request()` or `engine.generate()` samples an
independent output limit from 1 through 32 for each request. Set
`random_max_tokens=64` to sample from 1 through 63 (the upper bound is exclusive),
or `max_tokens=32` for a fixed limit. The two options are mutually exclusive;
random bounds must be at least 2. EOS can still end generation before the limit.

All timestamps use `time.perf_counter()` and all durations are in seconds:

- `arrived_time`: request submission, before tokenization.
- `started_time`: start of the first model pass, after preparing input tensors.
- `first_token_time`: first generated token available on the host.
- `finished_time`: set by the runner when EOS or the output token limit is reached.
- `ttft`: first token minus arrival; includes tokenization and queueing.
- `prefill_time`: first token minus start; includes the first forward pass,
  greedy token selection, and device synchronization.
- `tpot`: `(finished_time - first_token_time) / (output_token_count - 1)`.
- `itls`: gaps between consecutive output tokens. The benchmark pools them across
  requests, so its peak ITL is the longest stall between any request's tokens.
- `latency`: finish minus arrival.
- `queue_time`: start minus arrival; includes tokenization and input preparation.
- `tokens_per_second`: output token count divided by finish minus start; includes
  prefill and time spent serving other requests while active, but excludes queueing.
  `--show-requests` prints each request's rate. The benchmark's throughput line is
  instead total output tokens divided by total elapsed time.
  Rates are `None` for unstarted/unfinished requests or nonpositive elapsed time.

Metrics are `None` until their timestamps exist. TPOT is also `None` for fewer
than two output tokens. The runner uses a per-request KV cache: prefill processes
the prompt, and subsequent decode steps
process only the latest generated token.
The synchronous engine is intended for use from one thread.

## Continuous batching

`ContinuousBatchRunner` keeps up to `--slots` (`max_batch_size` in Python) requests
active and refills free slots from the queue every iteration. Each iteration runs
up to two dense forward passes: one prefills all newcomers, filling their KV caches
and producing their first tokens, then one decodes the requests that were already
active. Existing decodes wait while newcomers prefill. EOS and token limits release
caches and free slots for the next iteration.

```python
from batching import ContinuousBatchRunner, Request

runner = ContinuousBatchRunner(
    max_batch_size=4,
    cfg_path="config/config.json",
    loader_path="config/model.safetensors",
)
runner.add(Request(0, [9707], [], 32, runner.eos_token_ids))
completed = runner.run()
```

This runner creates a request-owned KV cache on admission when one was not
provided; caching is always enabled. Storage is allocated per layer during
prefill, using the request's prompt length plus `max_tokens - 1` as capacity.
Prompts and cached K/V are padded to the longest in each batch, with per-request
positions and masks. There is no shared persistent batch cache or explicit memory pool.
`run()` is synchronous and returns all completed requests after draining the
queues, in completion order; it does not stream results or support concurrent
queue mutation. Use `Engine(runner_type="continuous")` or the benchmark flag:

```sh
python benchmark.py --continuous --slots 4 --num-requests 20
```

## Random prompt benchmark

Generate simple prompts, submit them all to the engine, drain the static runner,
and print average and peak TTFT, prefill time, TPOT, ITL, queue time, and latency:

```sh
python benchmark.py --num-requests 20 --batch-size 4 --max-tokens 32 --seed 42
python benchmark.py --num-requests 5 --max-tokens 8 --show-requests
python benchmark.py --compare-runners --random-max-tokens 64
```

Without either token-limit flag, the benchmark samples limits from 1 through 32.
`--random-max-tokens X` uses limits strictly less than X; `--max-tokens N` keeps
every limit fixed at N. Limits are seeded by `--seed`
and reused across runners, batch sizes, and cache modes for fair comparisons.

Text prompts are only about 9 tokens long. To test longer prompts, use
`--input-len N` for random-token prompts averaging N tokens, and `--range-ratio R`
to vary their lengths uniformly by ±R (0 to <1):

```sh
python benchmark.py --continuous --slots 8 --num-requests 100 \
  --input-len 512 --range-ratio 0.8 --random-max-tokens 256
```

The report uses milliseconds and includes the request ID for each peak, valid
sample counts, token totals, elapsed time, and request/output-token throughput.
Use `--show-requests` to inspect the prompt and output for each ID. Use `--device`
to choose CPU, MPS, or CUDA.

`PromptDataset(seed=42).generate(20)` in `dataset.py` returns a list of random
topic/template combinations. Equal seeds on fresh instances produce the same
prompts; duplicates are allowed. Reusing an instance advances its random stream.

This is a queued burst workload: later batches wait for earlier batches, so their
TTFT and latency include that wait. Model/tokenizer loading and dataset generation
are excluded from elapsed time; tokenization and inference are included. Each run
is preceded by an untimed one-request warmup; it uses a request ID. Averages give
each valid request equal weight, except ITL, which weights each gap equally; TPOT excludes requests with fewer than two output
tokens. Peak TPOT is the largest request-average TPOT; peak ITL shows the slowest individual
token. Peak ties show the first request ID.

## Generation optimizations

Generation projects only the last valid hidden state per request to vocabulary
logits; full-sequence model logits remain available through the default model
API. Equal-length input batches also use a single tensor allocation. Both
optimizations apply to static and continuous runners for a fair comparison.

## KV cache

Each `Request.kv_cache` is a `KVCacheManager` containing one `KVCache` per model
layer. Each layer stores two tensors, `k` (after rotary positional encoding) and
`v`, with shape `(sequence_length, num_key_value_heads, head_dim)`. Queries are
computed for new tokens and are not cached. Prompt padding is never stored.

Caches are passed into model/attention forward calls so a shared model can serve
multiple independent requests. An empty cache performs full causal prefill and
stores K/V; subsequent calls supply only new tokens and attend to the cached
prefix plus those tokens. Rotary positions and causal/padding masks account for
each request's own cached length. Calling `model(token_ids)` without caches still
uses full-sequence attention without retaining state.

The runner reserves each request's maximum prompt-plus-decode length. Each layer
allocates its K/V tensors on the first forward pass, when the device and head
shape are known, then writes new tokens into the next free positions. Only the
populated prefix is exposed to attention; unused capacity is never attended to.
The runner releases the request's cache at completion. Standalone cache managers
without a request limit grow their buffers geometrically when needed. Cached
tensors are detached from autograd and intended for inference. Reserving the
maximum length avoids repeated concatenation but can use more memory when
requests finish early.

### Compare cached and uncached static batching

```sh
python benchmark.py --num-requests 20 --batch-size 4 --max-tokens 32 --compare-kv-cache
```

This performs two runs: uncached first, then cached, reusing the same loaded model,
exact prompt list, prompt order, batch size, and output token limit. Each run gets
fresh requests and timestamps. Request IDs remain unique across runs; prompt
indices in `--show-requests` identify the matching inputs. Both runs print their
own metrics, followed by a generated-token agreement count. Floating-point
variation can produce different outputs and therefore different EOS stopping
points, even with identical initial batch membership.

Without flags the benchmark uses caching. `--no-kv-cache` runs only the uncached
version. These two flags are mutually exclusive. Each run gets a one-request warmup, but
run order can still affect timing.

In Python, use `engine.generate(prompts, use_kv_cache=False)` or
`engine.add_request(prompt, use_kv_cache=False)` to disable caching. The engine
still enables caching by default. `Request.kv_cache` itself is optional and defaults
to `None`: those requests recompute the full sequence each step. Requests with a
`KVCacheManager` process only new tokens after prefill. Both kinds can coexist in
a batch.

### Runner comparison

`Runner` in `batching.py` is the shared abstract base for `SequentialRunner`
and `StaticBatchRunner`. It provides model loading, request validation, `add()`, token execution,
synchronization, and timing. Each subclass implements its own `run()` scheduling
loop and input preparation; the base `run()` is abstract.
`SequentialRunner` uses the same `Request` interface as `StaticBatchRunner`. It completes
one request before starting the next and constructs a single input row directly,
without padding. Cached and uncached generation are both supported.

```sh
# Static, naive (sequential), and continuous, with KV caching enabled:
python benchmark.py --num-requests 20 --batch-size 4 --compare-runners

# Static/sequential with and without caching, plus continuous with caching:
python benchmark.py --num-requests 20 --batch-size 4 --compare-runners --compare-kv-cache

# Naive/sequential only (--sequential is also supported):
python benchmark.py --num-requests 20 --naive

# Static only (also the default when no runner flag is provided):
python benchmark.py --num-requests 20 --static
```

To sweep batch sizes on the same generated prompts, list the slot counts. With
`--compare-runners`, both static and continuous use every size; sequential runs once:

```sh
python benchmark.py --num-requests 32 --max-tokens 32 --test-batch-sizes 1 2 4 8
python benchmark.py --num-requests 32 --test-batch-sizes 1,2,4,8 --compare-runners --compare-kv-cache
```

The benchmark prints metrics for every run and a comparison table with elapsed
time, output-token throughput, and elapsed-time speedup. With `--compare-runners`,
the sequential run is the speedup reference; otherwise the first listed batch
size is the reference. Cache modes are compared against the same cache setting.
The model is reused across sizes for each runner; each run gets new requests, timestamps,
and caches. Different batch sizes can change output tokens slightly due to
floating-point effects, so check the output agreement lines when interpreting
throughput and speedup. `--test-batch-sizes` and `--slots` are alternatives.

Use `Engine(runner_type="static")`, `Engine(runner_type="naive")` (also
`"sequential"`), or `Engine(runner_type="continuous")` in Python.
`--batch-size`/`--slots` controls static batch size and the active-request
limit for continuous batching; sequential
concurrency is always one. Continuous requires caching: `--no-kv-cache` is
rejected with `--continuous` or `--compare-runners`. Combining `--compare-runners`
and `--compare-kv-cache` runs five configurations per single batch size, skipping
the unsupported uncached continuous mode. All comparison runs
use the same prompt list/order and output limit, with fresh requests and caches.
Each runner loads its model outside the timed region. The benchmark reports
TTFT, prefill, TPOT, ITL, queue time, latency, and throughput separately for each run,
and compares output tokens against the first run. Requests are all queued before
execution, so later sequential requests include earlier requests' runtime in
their queue time and TTFT. Request IDs restart when a new engine is constructed.
Each run gets a one-request warmup, but run order can still affect timing.
