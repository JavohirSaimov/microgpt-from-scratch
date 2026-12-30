"""Byte-level BPE with deterministic training and lossless UTF-8 round trips."""
import json
from collections import Counter
from pathlib import Path


class BPETokenizer:
    BOS = 256
    EOS = 257

    def __init__(self, merges=None):
        self.merges = list(merges or [])
        self.ranks = {tuple(pair): i + 258 for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, token in self.ranks.items():
            self.vocab[token] = self.vocab[pair[0]] + self.vocab[pair[1]]

    @property
    def vocab_size(self):
        return 258 + len(self.merges)

    @staticmethod
    def _merge(tokens, pair, token):
        result = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                result.append(token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result

    @classmethod
    def train(cls, text, vocab_size=1024):
        if vocab_size < 258:
            raise ValueError("Byte BPE requires at least 258 tokens.")
        tokens = list(text.encode("utf-8"))
        merges = []
        while len(merges) + 258 < vocab_size:
            counts = Counter(zip(tokens, tokens[1:]))
            if not counts:
                break
            pair, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if count < 2:
                break
            tokens = cls._merge(tokens, pair, 258 + len(merges))
            merges.append(pair)
        return cls(merges)

    def encode(self, text, bos=False, eos=False):
        tokens = list(text.encode("utf-8"))
        while len(tokens) > 1:
            pair = min(zip(tokens, tokens[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            tokens = self._merge(tokens, pair, self.ranks[pair])
        return ([self.BOS] if bos else []) + tokens + ([self.EOS] if eos else [])

    def decode(self, tokens):
        return b"".join(self.vocab[t] for t in tokens if t not in (self.BOS, self.EOS)).decode(
            "utf-8", errors="replace"
        )

    def save(self, path):
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "model" in data:
            return FastBPETokenizer.load(path)
        return cls(data["merges"])


class FastBPETokenizer:
    """Rust-backed byte BPE for larger training corpora."""

    BOS = 0
    EOS = 1

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    @classmethod
    def train(cls, documents, vocab_size=8192):
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      special_tokens=["<|bos|>", "<|eos|>"])
        tokenizer.train_from_iterator(documents, trainer=trainer)
        return cls(tokenizer)

    def encode(self, text, bos=False, eos=False):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return ([self.BOS] if bos else []) + ids + ([self.EOS] if eos else [])

    def encode_documents(self, documents):
        ids = []
        for encoding in self.tokenizer.encode_batch(documents, add_special_tokens=False):
            ids.extend([self.BOS, *encoding.ids, self.EOS])
        return ids

    def decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def save(self, path):
        self.tokenizer.save(str(path))

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))


class CharacterTokenizer:
    def __init__(self, alphabet):
        self.alphabet = sorted(set(alphabet))
        self.ranks = {char: i for i, char in enumerate(self.alphabet)}

    @property
    def vocab_size(self):
        return len(self.alphabet)

    def encode(self, text):
        return [self.ranks[char] for char in text]

    def decode(self, tokens):
        return "".join(self.alphabet[token] for token in tokens)
