from pathlib import Path
import torch
from .tokenizer import BPETokenizer


def prepare_text(text_path, output_dir, vocab_size, validation_fraction=0.1):
    text = Path(text_path).read_text(encoding="utf-8")
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    split = int(len(text) * (1 - validation_fraction))
    train_text, validation_text = text[:split], text[split:]
    tokenizer = BPETokenizer.train(train_text, vocab_size)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output / "tokenizer.json")
    for name, part in (("train", train_text), ("val", validation_text)):
        tokens = tokenizer.encode(part, bos=True, eos=True)
        torch.save(torch.tensor(tokens, dtype=torch.long), output / f"{name}.pt")
    return tokenizer


class TokenDataset:
    def __init__(self, tokens, context_length):
        self.tokens = tokens
        self.context_length = context_length
        if len(tokens) <= context_length:
            raise ValueError("Dataset split must contain more tokens than context length.")

    def batch(self, batch_size, device, generator=None):
        starts = torch.randint(len(self.tokens) - self.context_length, (batch_size,), generator=generator)
        offsets = torch.arange(self.context_length + 1)
        windows = self.tokens[starts[:, None] + offsets]
        return windows[:, :-1].to(device), windows[:, 1:].to(device)
