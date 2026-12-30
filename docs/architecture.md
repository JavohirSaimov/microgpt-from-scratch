# Architecture and training

MicroGPT models a token sequence with the factorization

`p(x₁, …, xₜ) = ∏ᵢ p(xᵢ | x₁, …, xᵢ₋₁)`.

## Tokenization

The BPE tokenizer begins with all 256 byte values and reserves two special IDs for sequence boundaries. Training repeatedly merges the most frequent adjacent pair, with a stable tie-break rule. Encoding applies the learned merges in rank order. Decoding concatenates bytes and decodes UTF-8.

## Decoder

A model with hidden width D and H attention heads has head dimension d = D/H. A sequence of B batches of T tokens is embedded into a tensor of shape [B, T, D].

One attention layer projects the hidden states into queries, keys, and values with shape [B, H, T, d].

```
A = softmax(QKᵀ / sqrt(d) + M)
Attention(Q,K,V) = AV
```

The mask M contains zero for positions at or before the query and negative infinity for later positions. Each block applies pre-normalization, attention, residual addition, a GELU feed-forward network of width 4D, and a second residual addition. Final normalized hidden states are projected into the vocabulary with the input embedding matrix.

## Modern decoder (14M)

The modern configuration uses six decoder blocks, width 384, six attention heads, a 1,024-wide gated feed-forward layer, context length 256 and 8,192 vocabulary entries. It contains 13,776,768 trainable parameters. The original GELU / LayerNorm baseline remains available.

- **Rotary positional embeddings (RoPE):** pairs of query and key coordinates are rotated by position-dependent angles before attention. Cached keys retain their original rotation; new queries and keys use the cache length as position offset.
- **RMSNorm:** multiply the input by the reciprocal square root of its mean square plus epsilon, then by a learned scale. The variance computation uses float32.
- **SwiGLU:** two linear projections yield a value and a gate. The gate applies SiLU, then multiplies the value elementwise before projecting back to the hidden width.
- **Fused attention:** the modern training profile uses PyTorch scaled dot-product attention on the same explicit Q/K/V projections. The reference implementation remains selectable through the configuration.

## Objective

Training pairs each token with its immediate successor and minimizes average cross entropy over the sampled windows. AdamW updates parameters from gradients. The scheduler warms the learning rate up linearly and then decays it with a cosine schedule.

The validation split is constructed before training the tokenizer, avoiding vocabulary learning from evaluation text. Fixed evaluation seeds make measurements comparable within the same run.

## Decoding

Greedy decoding selects the highest-scoring token. Temperature, top-k and nucleus sampling alter the token distribution before sampling. Cached keys and values allow one-token decoding while the input fits within the context window. When the window slides, cached tensors are recomputed to preserve the learned absolute position semantics.

## Experiment reporting

Record corpus provenance, tokenizer vocabulary size, model configuration, training seed, optimizer settings, hardware and precision. Report loss, perplexity, inference throughput and peak GPU allocation. A smoke test on the included synthetic text only establishes that the pipeline executes. A useful language model requires a much larger and more diverse dataset.
