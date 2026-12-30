import argparse
import json
import math
import time
from pathlib import Path
import torch
import yaml
from .config import GPTConfig
from .dataset import prepare_text, TokenDataset
from .generation import generate
from .tokenizer import BPETokenizer
from .trainer import TrainConfig, evaluate, evaluate_full, load_model, select_device, train


def main():
    parser = argparse.ArgumentParser(prog="python -m microgpt")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--text", required=True)
    prepare.add_argument("--output", default="data/processed")
    prepare.add_argument("--vocab-size", type=int, default=1024)
    training = commands.add_parser("train")
    training.add_argument("--config", default="configs/tiny.yaml")
    training.add_argument("--data", default="data/processed")
    training.add_argument("--output", default="runs/tiny")
    training.add_argument("--resume")
    inference = commands.add_parser("generate")
    inference.add_argument("--checkpoint", required=True)
    inference.add_argument("--prompt", default="")
    inference.add_argument("--tokens", type=int, default=100)
    inference.add_argument("--temperature", type=float, default=0.8)
    inference.add_argument("--top-k", type=int, default=40)
    inference.add_argument("--top-p", type=float, default=0.95)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--data", default="data/processed")
    evaluation.add_argument("--batches", type=int, default=20)
    evaluation.add_argument("--batch-size", type=int, default=8)
    evaluation.add_argument("--full", action="store_true", help="Score every validation target once.")
    for command in (training, inference, evaluation):
        command.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "prepare":
        tokenizer = prepare_text(args.text, args.output, args.vocab_size)
        print(f"Prepared dataset with {tokenizer.vocab_size} tokens in vocabulary.")
    elif args.command == "train":
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        train(GPTConfig(**config["model"]), TrainConfig(**config["training"]),
              args.data, args.output, args.device, args.resume)
    else:
        device = select_device(args.device)
        model, _ = load_model(args.checkpoint, device)
        if args.command == "generate":
            tokenizer = BPETokenizer.load(Path(args.checkpoint).parent / "tokenizer.json")
            tokens = torch.tensor([tokenizer.encode(args.prompt, bos=True)], device=device)
            begin = time.perf_counter()
            result = generate(model, tokens, args.tokens, args.temperature, args.top_k,
                              args.top_p, tokenizer.EOS)
            print(tokenizer.decode(result[0].tolist()))
            print(f"Generated {result.size(1) - tokens.size(1)} tokens in {time.perf_counter() - begin:.2f}s")
        else:
            data = TokenDataset(torch.load(Path(args.data) / "val.pt", weights_only=True),
                                model.config.context_length)
            if args.full:
                loss, targets = evaluate_full(model, data, args.batch_size, device)
            else:
                loss = evaluate(model, data, args.batch_size, args.batches, device)
                targets = args.batches * args.batch_size * model.config.context_length
            print(json.dumps({"validation_loss": loss, "perplexity": math.exp(min(loss, 80)),
                              "targets": targets, "full_validation": args.full}))


if __name__ == "__main__":
    main()
