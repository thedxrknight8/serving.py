"""Generate prompts and compare static, naive (sequential), and continuous runners."""

import argparse
import random
from statistics import mean
from time import perf_counter

from batching import Request
from dataset import PromptDataset, random_token_prompts
from engine import Engine, resolve_max_tokens

WARMUP_TOKENS = 4


def print_metrics(requests: list[Request], elapsed: float) -> None:
    input_tokens = sum(len(req.toks) for req in requests)
    output_tokens = sum(len(req.output_toks) for req in requests)
    print(f"Requests: {len(requests)} | Input tokens: {input_tokens} | Output tokens: {output_tokens}")
    print(f"Elapsed: {elapsed:.3f} s (tokenization + queueing + generation)")
    if elapsed > 0:
        print(f"Throughput: {len(requests) / elapsed:.2f} requests/s | "
              f"{output_tokens / elapsed:.2f} output tokens/s")
    print()
    print(f"{'Metric (ms)':<20} {'Average':>12} {'Peak':>12} {'Peak request ID':>17} {'Samples':>9}")
    for name in ('ttft', 'prefill_time', 'tpot', 'itl', 'queue_time', 'latency'):
        if name == 'itl':
            # Pool every token gap, so long requests contribute more samples.
            samples = [(req.request_id, gap) for req in requests for gap in req.itls]
        else:
            samples = [(req.request_id, value) for req in requests
                       if (value := getattr(req, name)) is not None]
        if not samples:
            print(f"{name:<20} {'N/A':>12} {'N/A':>12} {'N/A':>17} {0:>9}")
            continue
        peak_id, peak = max(samples, key=lambda sample: sample[1])
        average = mean(value for _, value in samples)
        print(f"{name:<20} {average * 1000:>12.3f} {peak * 1000:>12.3f} "
              f"{peak_id:>17} {len(samples):>9}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-requests', type=int, default=20)
    size_flags = parser.add_mutually_exclusive_group()
    size_flags.add_argument('--slots', '--batch-size', dest='batch_size', type=int, default=None,
                        help='Maximum concurrent requests (default: 4)')
    size_flags.add_argument('--test-batch-sizes', nargs='+', metavar='N',
                            help='Run selected batching runners at each size, e.g. 1 2 4 8 or 1,2,4,8')
    token_flags = parser.add_mutually_exclusive_group()
    token_flags.add_argument('--max-tokens', type=int,
                             help='Fixed output limit for every request (default: random 1..32)')
    token_flags.add_argument('--random-max-tokens', type=int,
                             help='Exclusive upper bound for random per-request output limits (minimum: 2)')
    parser.add_argument('--input-len', type=int,
                        help='Use random-token prompts of this mean length instead of text prompts')
    parser.add_argument('--range-ratio', type=float, default=0.0,
                        help='Vary --input-len uniformly by this fraction, 0 to <1 (default: 0)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu', help='cpu, mps, or cuda')
    parser.add_argument('--show-requests', action='store_true',
                        help='Print prompts and generated text with their request IDs')
    cache_flags = parser.add_mutually_exclusive_group()
    cache_flags.add_argument('--compare-kv-cache', action='store_true',
                             help='Run the same prompts without and with KV caching')
    cache_flags.add_argument('--no-kv-cache', action='store_true',
                             help='Run once with KV caching disabled')
    runner_flags = parser.add_argument_group('runner selection')
    runner_flags.add_argument('--static', action='store_true',
                              help='Run static batching (default); combine with --continuous to run both')
    runner_flags.add_argument('--compare-runners', action='store_true',
                              help='Compare static, naive (sequential), and continuous on identical prompts')
    runner_flags.add_argument('--sequential', '--naive', action='store_true',
                              help='Run only the sequential runner (one request at a time)')
    runner_flags.add_argument('--continuous', action='store_true',
                              help='Run continuous batching (requires KV caching); combine with --static to run both')
    args = parser.parse_args()
    if ((args.compare_runners and (args.static or args.sequential or args.continuous))
            or (args.sequential and (args.static or args.continuous))):
        parser.error('runner flags are mutually exclusive except --static with --continuous')
    if args.num_requests < 1 or (args.max_tokens is not None and args.max_tokens < 0):
        parser.error('num-requests must be positive; max-tokens must be nonnegative')
    if args.random_max_tokens is not None and args.random_max_tokens < 2:
        parser.error('--random-max-tokens must be at least 2 (exclusive upper bound)')
    if args.input_len is not None and args.input_len < 1:
        parser.error('--input-len must be positive')
    if not 0 <= args.range_ratio < 1:
        parser.error('--range-ratio must be at least 0 and less than 1')
    if args.range_ratio and args.input_len is None:
        parser.error('--range-ratio requires --input-len')
    if args.sequential and args.test_batch_sizes:
        parser.error('--test-batch-sizes requires static or continuous batching; use --compare-runners to include sequential')
    if args.no_kv_cache and (args.continuous or args.compare_runners):
        parser.error('continuous batching requires KV caching; omit --no-kv-cache')
    if args.continuous and args.compare_kv_cache:
        parser.error('--continuous requires KV caching; use --compare-runners --compare-kv-cache to compare supported modes')
    if args.test_batch_sizes:
        sizes = [size.strip() for group in args.test_batch_sizes for size in group.split(',')
                 if size.strip()]
        try:
            batch_sizes = [int(size) for size in sizes]
        except ValueError:
            parser.error('--test-batch-sizes expects positive integers')
        if not batch_sizes or any(size < 1 for size in batch_sizes) or len(set(batch_sizes)) != len(batch_sizes):
            parser.error('--test-batch-sizes must contain distinct positive integers')
    else:
        batch_sizes = [args.batch_size if args.batch_size is not None else 4]
    if any(size < 1 for size in batch_sizes):
        parser.error('--slots/--batch-size must be positive')

    if args.input_len is not None:
        prompts = random_token_prompts(args.num_requests, args.input_len, args.range_ratio, args.seed)
    else:
        prompts = PromptDataset(seed=args.seed).generate(args.num_requests)
    rng = random.Random(args.seed)
    token_limits = [resolve_max_tokens(args.max_tokens, args.random_max_tokens, rng)
                    for _ in prompts]
    print(f"Batch sizes: {batch_sizes} | "
          f"seed: {args.seed} | device: {args.device}")
    if args.input_len is not None:
        print(f"Random-token prompts: {args.input_len} tokens +/-{args.range_ratio:.0%}")
    if args.max_tokens is None:
        print("Random max_tokens generated for each request")
    else:
        print(f"max_tokens per request: {args.max_tokens}")
    modes = [False, True] if args.compare_kv_cache else [not args.no_kv_cache]
    runners = ['static', 'sequential', 'continuous'] if args.compare_runners else (
        [name for name, selected in (('static', args.static), ('sequential', args.sequential),
                                    ('continuous', args.continuous)) if selected] or ['static']
    )
    if args.compare_runners and args.compare_kv_cache:
        print('Continuous batching runs with KV caching only; static and sequential run both modes.')
    baseline = None
    results = []
    for runner_type in runners:
        engine = Engine(max_batch_size=batch_sizes[0], device=args.device, runner_type=runner_type)
        for slots in ([1] if runner_type == 'sequential' else batch_sizes):
            if runner_type != 'sequential':
                engine.runner.max_batch_size = slots
            for use_kv_cache in ([True] if runner_type == 'continuous' else modes):
                print(f"\n=== {runner_type} | slots {slots} | KV cache {'enabled' if use_kv_cache else 'disabled'} ===")
                # Untimed warmup: one request, enough tokens to run prefill and decode.
                engine.generate(prompts[:1], max_tokens=WARMUP_TOKENS, use_kv_cache=use_kv_cache)
                started = perf_counter()
                requests = [engine.add_request(prompt, max_tokens=limit, use_kv_cache=use_kv_cache)
                            for prompt, limit in zip(prompts, token_limits)]
                engine.run()
                elapsed = perf_counter() - started
                print_metrics(requests, elapsed)
                results.append((runner_type, slots, use_kv_cache, elapsed,
                                sum(len(req.output_toks) for req in requests)))
                if args.show_requests:
                    for index, (prompt, req) in enumerate(zip(prompts, requests)):
                        print(f"\nPrompt {index}, request {req.request_id}: {prompt}")
                        print(f"Output: {engine.decode(req)!r}")
                        rate = req.tokens_per_second
                        print(f"Output tokens/s: {rate:.2f}" if rate is not None else "Output tokens/s: N/A")
                if baseline is not None:
                    mismatches = [i for i, (a, b) in enumerate(zip(baseline, requests))
                                  if a.output_toks != b.output_toks]
                    print(f"\nOutput token agreement with first run: {len(requests) - len(mismatches)}/{len(requests)} prompts")
                    if mismatches:
                        print(f"Differing prompt indices: {mismatches}")
                if baseline is None:
                    baseline = requests
        # Release this model before loading the next runner's model.
        del engine

    if len(results) > 1:
        print("\nComparison (elapsed includes tokenization and generation):")
        print(f"{'Runner':<12} {'Slots':>5} {'Cache':>8} {'Elapsed (s)':>13} {'Output tok/s':>14} {'Speedup':>9}")
        for runner_type, slots, use_kv_cache, elapsed, output_tokens in results:
            same_cache = [row for row in results if row[2] == use_kv_cache]
            reference = next((row for row in same_cache if row[0] == 'sequential'), same_cache[0])
            speedup = reference[3] / elapsed
            print(f"{runner_type:<12} {slots:>5} {('on' if use_kv_cache else 'off'):>8} "
                  f"{elapsed:>13.3f} {output_tokens / elapsed:>14.2f} {speedup:>8.2f}x")
        reference_name = 'sequential' if 'sequential' in runners else f'first listed size ({batch_sizes[0]})'
        print(f"Speedup uses elapsed time versus {reference_name} with the same cache setting.")


if __name__ == '__main__':
    main()
