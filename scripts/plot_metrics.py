"""Plot loss and perplexity from a training run."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, default=Path("training.png"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.metrics.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Metrics file is empty.")
    steps = [row["step"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(steps, [row["train_loss"] for row in rows], label="Train")
    axes[0].plot(steps, [row["val_loss"] for row in rows], label="Validation")
    axes[0].set(xlabel="Step", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(steps, [row["perplexity"] for row in rows])
    axes[1].set(xlabel="Step", ylabel="Perplexity")
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
