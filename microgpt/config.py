from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    context_length: int = 256
    embedding_dim: int = 384
    layers: int = 6
    heads: int = 6
    dropout: float = 0.1
    architecture: str = "baseline"
    ffn_hidden_dim: int | None = None
    fused_attention: bool = False
    rope_theta: float = 10000.0

    def __post_init__(self):
        if min(self.vocab_size, self.context_length, self.embedding_dim,
               self.layers, self.heads) < 1:
            raise ValueError("Model dimensions must be positive.")
        if self.embedding_dim % self.heads:
            raise ValueError("Embedding dimension must be divisible by heads.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be between 0 and 1.")
        if self.architecture not in ("baseline", "modern"):
            raise ValueError("Architecture must be baseline or modern.")
        if self.architecture == "modern" and (self.embedding_dim // self.heads) % 2:
            raise ValueError("Rotary attention requires an even head dimension.")
        if self.ffn_hidden_dim is not None and self.ffn_hidden_dim < 1:
            raise ValueError("Feed-forward dimension must be positive.")
        if self.rope_theta <= 0:
            raise ValueError("RoPE theta must be positive.")
