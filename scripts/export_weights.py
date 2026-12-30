"""Export a lightweight inference checkpoint and its matching tokenizer."""
import argparse
import shutil
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.pt"
    torch.save({"model_config": state["model_config"], "model": state["model"],
                "step": state["step"], "best_val": state["best_val"]}, path)
    shutil.copy2(args.checkpoint.parent / "tokenizer.json", args.output / "tokenizer.json")
    print(f"Exported {path.stat().st_size / 2**20:.1f} MiB inference checkpoint to {path}")


if __name__ == "__main__":
    main()
