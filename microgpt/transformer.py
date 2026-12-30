from torch import nn
from .attention import CausalSelfAttention
from .layers import RMSNorm, SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.embedding_dim
        modern = config.architecture == "modern"
        normalization = RMSNorm if modern else nn.LayerNorm
        self.norm1 = normalization(width)
        self.attention = CausalSelfAttention(config)
        self.norm2 = normalization(width)
        self.feed_forward = SwiGLU(width, config.ffn_hidden_dim or (8 * width // 3), config.dropout) if modern else nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(config.dropout),
        )

    def forward(self, x, cache=None):
        attention, new_cache = self.attention(self.norm1(x), cache)
        x = x + attention
        return x + self.feed_forward(self.norm2(x)), new_cache
