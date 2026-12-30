"""Modern decoder layers implemented from their mathematical definitions."""
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta=10000.0, max_positions=4096):
        super().__init__()
        frequencies = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.arange(max_positions, dtype=torch.float32)[:, None] * frequencies[None, :]
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, q, k, offset=0):
        end = offset + q.size(-2)
        cos = self.cos[offset:end].to(q.dtype)
        sin = self.sin[offset:end].to(q.dtype)

        def rotate(x):
            first, second = x[..., ::2], x[..., 1::2]
            return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)

        return rotate(q), rotate(k)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden_dim, dropout):
        super().__init__()
        self.input = nn.Linear(width, 2 * hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate, value = self.input(x).chunk(2, dim=-1)
        return self.dropout(self.output(F.silu(gate) * value))
