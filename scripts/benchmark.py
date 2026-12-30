"""Measure inference throughput for a trained checkpoint."""
import argparse
import json
import time
from pathlib import Path
import torch
from microgpt.generation import generate
from microgpt.tokenizer import BPETokenizer
from microgpt.trainer import load_model, select_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    device = select_device(args.device)
    model, _ = load_model(args.checkpoint, device)
    tokenizer = BPETokenizer.load(Path(args.checkpoint).parent / "tokenizer.json")
    inputs = torch.tensor([tokenizer.encode(args.prompt, bos=True)], device=device)
    for use_cache in (False, True):
        generate(model, inputs, 4, temperature=0, use_cache=use_cache)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        generate(model, inputs, args.tokens, temperature=0, use_cache=use_cache)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        result = {"device": str(device), "kv_cache": use_cache, "seconds": elapsed,
                  "tokens_per_second": args.tokens / elapsed, "parameters": model.parameter_count()}
        if device.type == "cuda":
            result["peak_cuda_memory_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        print(json.dumps(result))


if __name__ == "__main__":
    main()
