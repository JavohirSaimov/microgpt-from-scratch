"""Download bounded, official TinyStories splits and tokenize complete stories."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import torch
from microgpt.tokenizer import FastBPETokenizer

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
FILES = {"train": "TinyStories-train.txt", "val": "TinyStories-valid.txt"}
DELIMITER = "<|endoftext|>"


def download_prefix(split, limit, path):
    url = f"{BASE}/{FILES[split]}?download=true"
    request = Request(url, headers={"Range": f"bytes=0-{limit - 1}", "User-Agent": "MicroGPT/0.2"})
    with urlopen(request, timeout=120) as response:
        raw = response.read(limit)
    text = raw.decode("utf-8", errors="ignore")
    stories = [story.strip() for story in text.split(DELIMITER)[:-1] if story.strip()]
    if not stories:
        raise ValueError(f"No complete stories found in {split} download.")
    path.write_text("\n<|endoftext|>\n".join(stories) + "\n<|endoftext|>\n", encoding="utf-8")
    return stories, {"source": url, "bytes": len(raw), "sha256_prefix": hashlib.sha256(raw).hexdigest(),
                     "stories": len(stories)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/processed/tinystories")
    parser.add_argument("--train-mib", type=int, default=20)
    parser.add_argument("--val-mib", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    if min(args.train_mib, args.val_mib) < 1:
        parser.error("Download sizes must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    train, train_meta = download_prefix("train", args.train_mib * 1024**2, output / "train.txt")
    print(f"Downloaded {len(train):,} complete train stories", flush=True)
    val, val_meta = download_prefix("val", args.val_mib * 1024**2, output / "val.txt")
    print(f"Downloaded {len(val):,} complete validation stories", flush=True)
    tokenizer = FastBPETokenizer.train(train, args.vocab_size)
    tokenizer.save(output / "tokenizer.json")
    for name, stories, meta in (("train", train, train_meta), ("val", val, val_meta)):
        token_ids = tokenizer.encode_documents(stories)
        torch.save(torch.tensor(token_ids, dtype=torch.long), output / f"{name}.pt")
        meta["tokens"] = len(token_ids)
        print(f"{name}: {len(token_ids):,} tokens", flush=True)
    metadata = {"dataset": "roneneldan/TinyStories", "license": "CDLA-Sharing-1.0",
                "tokenizer_vocab": tokenizer.vocab_size, "train": train_meta, "val": val_meta}
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
