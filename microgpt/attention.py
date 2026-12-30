import torch
from torch import nn
from torch.nn import functional as F
from .layers import RotaryEmbedding


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.embedding_dim // config.heads
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim)
        self.projection = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.rotary = (RotaryEmbedding(self.head_dim, config.rope_theta, config.context_length)
                       if config.architecture == "modern" else None)
        self.fused_attention = config.fused_attention

    def forward(self, x, cache=None):
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
                   for t in (q, k, v))
        past = 0 if cache is None else cache[0].size(2)
        if self.rotary is not None:
            q, k = self.rotary(q, k, past)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        mask = None
        if not self.fused_attention or (past and length > 1):
            query_positions = torch.arange(past, past + length, device=x.device)
            key_positions = torch.arange(k.size(2), device=x.device)
            mask = key_positions[None, :] <= query_positions[:, None]
        if self.fused_attention:
            dropout = self.dropout.p if self.training else 0.0
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                is_causal=not past, dropout_p=dropout,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = self.dropout(scores.float().softmax(dim=-1).to(q.dtype))
            y = weights @ v
        y = y.transpose(1, 2).contiguous().reshape(batch, length, channels)
        return self.dropout(self.projection(y)), (k, v)
