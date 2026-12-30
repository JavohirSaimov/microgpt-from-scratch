import torch
from torch import nn
from torch.nn import functional as F
from .transformer import TransformerBlock
from .layers import RMSNorm


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = (nn.Embedding(config.context_length, config.embedding_dim)
                                   if config.architecture == "baseline" else None)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.embedding_dim) if config.architecture == "modern" else nn.LayerNorm(config.embedding_dim)
        self.head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.apply(self._initialize)
        self.head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens, targets=None, cache=None, use_cache=False):
        past = 0 if cache is None else cache[0][0].size(2)
        length = tokens.size(1)
        if not 0 < length <= self.config.context_length - past:
            raise ValueError("Sequence exceeds model context or is empty.")
        x = self.token_embedding(tokens)
        if self.position_embedding is not None:
            positions = torch.arange(past, past + length, device=tokens.device)
            x = x + self.position_embedding(positions)
        x = self.dropout(x)
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, layer_cache = block(x, None if cache is None else cache[i])
            if use_cache:
                new_cache.append(layer_cache)
        logits = self.head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
        )
        return logits, loss, new_cache if use_cache else None

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())
