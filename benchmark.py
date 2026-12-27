"""Generate prompts and compare static/sequential runners and KV caching."""

import argparse
from statistics import mean
from time import perf_counter

from batching import Request
from dataset import PromptDataset
from engine import Engine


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
    for name in ('ttft', 'prefill_time', 'tpot', 'queue_time', 'latency'):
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
                        help='Maximum concurrent requests per static batch (default: 4)')
    size_flags.add_argument('--test-batch-sizes', nargs='+', metavar='N',
                            help='Run static batching at each listed size, e.g. 1 2 4 8 or 1,2,4,8')
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu', help='cpu, mps, or cuda')
    parser.add_argument('--show-requests', action='store_true',
                        help='Print prompts and generated text with their request IDs')
    cache_flags = parser.add_mutually_exclusive_group()
    cache_flags.add_argument('--compare-kv-cache', action='store_true',
                             help='Run the same prompts without and with KV caching')
    cache_flags.add_argument('--no-kv-cache', action='store_true',
                             help='Run once with KV caching disabled')
    runner_flags = parser.add_mutually_exclusive_group()
    runner_flags.add_argument('--compare-runners', action='store_true',
                              help='Compare static batching and sequential execution on identical prompts')
    runner_flags.add_argument('--sequential', action='store_true',
                              help='Run only the sequential runner (one request at a time)')
    args = parser.parse_args()
    if args.num_requests < 1 or args.max_tokens < 0:
        parser.error('num-requests must be positive; max-tokens must be nonnegative')
    if args.sequential and args.test_batch_sizes:
        parser.error('--test-batch-sizes requires a static runner; use --compare-runners to include sequential')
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

    prompts = PromptDataset(seed=args.seed).generate(args.num_requests)
    print(f"Static batch sizes: {batch_sizes} | "
          f"max output tokens/request: {args.max_tokens} | seed: {args.seed} | device: {args.device}")
    modes = [False, True] if args.compare_kv_cache else [not args.no_kv_cache]
    runners = ['static', 'sequential'] if args.compare_runners else [
        'sequential' if args.sequential else 'static'
    ]
    baseline = None
    results = []
    for runner_type in runners:
        engine = Engine(max_batch_size=batch_sizes[0], device=args.device, runner_type=runner_type)
        for slots in (batch_sizes if runner_type == 'static' else [1]):
            if runner_type == 'static':
                engine.runner.max_batch_size = slots
            for use_kv_cache in modes:
                print(f"\n=== {runner_type} | slots {slots} | KV cache {'enabled' if use_kv_cache else 'disabled'} ===")
                started = perf_counter()
                requests = engine.generate(prompts, max_tokens=args.max_tokens, use_kv_cache=use_kv_cache)
                elapsed = perf_counter() - started
                print_metrics(requests, elapsed)
                results.append((runner_type, slots, use_kv_cache, elapsed,
                                sum(len(req.output_toks) for req in requests)))
                if args.show_requests:
                    for index, (prompt, req) in enumerate(zip(prompts, requests)):
                        print(f"\nPrompt {index}, request {req.request_id}: {prompt}")
                        print(f"Output: {engine.decode(req)!r}")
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
