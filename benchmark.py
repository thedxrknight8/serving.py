"""Generate a prompt dataset, run static batching, and print request metrics."""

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
    print("\nAverages are per request; unavailable metrics are excluded. "
          "Peak ties show the first request ID.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-requests', type=int, default=20)
    parser.add_argument('--slots', '--batch-size', dest='batch_size', type=int, default=4,
                        help='Maximum concurrent requests per static batch (default: 4)')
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
    args = parser.parse_args()
    if args.num_requests < 1 or args.batch_size < 1 or args.max_tokens < 0:
        parser.error('num-requests and slots/batch-size must be positive; max-tokens must be nonnegative')

    prompts = PromptDataset(seed=args.seed).generate(args.num_requests)
    engine = Engine(max_batch_size=args.batch_size, device=args.device)
    print(f"Static batching | batch size: {args.batch_size} | "
          f"max output tokens/request: {args.max_tokens} | seed: {args.seed} | device: {args.device}")
    modes = [False, True] if args.compare_kv_cache else [not args.no_kv_cache]
    previous = None
    for use_kv_cache in modes:
        print(f"\n=== KV cache {'enabled' if use_kv_cache else 'disabled'} ===")
        started = perf_counter()
        requests = engine.generate(prompts, max_tokens=args.max_tokens, use_kv_cache=use_kv_cache)
        elapsed = perf_counter() - started
        print_metrics(requests, elapsed)
        if args.show_requests:
            for index, (prompt, req) in enumerate(zip(prompts, requests)):
                print(f"\nPrompt {index}, request {req.request_id}: {prompt}")
                print(f"Output: {engine.decode(req)!r}")
        if previous is not None:
            mismatches = [i for i, (a, b) in enumerate(zip(previous, requests))
                          if a.output_toks != b.output_toks]
            print(f"\nOutput token agreement: {len(requests) - len(mismatches)}/{len(requests)} prompts")
            if mismatches:
                print(f"Differing prompt indices: {mismatches}")
        previous = requests


if __name__ == '__main__':
    main()
