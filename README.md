# MicroGPT from Scratch

A compact, transparent decoder-only Transformer for learning how language models are built, trained and evaluated. The architecture is implemented directly using PyTorch tensor operations and basic neural network layers.

**13.78M parameters · 6.14M training targets · 12.33 validation perplexity · 11 local tests passed**

[Download model weights](https://github.com/JavohirSaimov/microgpt-from-scratch/releases/tag/v0.2.0) · [Model card](MODEL_CARD.md) · [Architecture details](docs/architecture.md) · [Training results](#modern-14m-results)

![MicroGPT modern decoder architecture](assets/modern-architecture.png)

## Overview

MicroGPT is an end-to-end educational language-model implementation. Beginning with raw English stories, it learns a byte-level BPE vocabulary, builds a causal decoder from projections and attention, trains from random initialization on a laptop GPU, evaluates held-out tokens and exports a checkpoint usable in a text-generation CLI or Gradio playground. The repository contains both the original baseline and a modern decoder so the architecture changes can be studied independently.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python 3.12 |
| Training and inference | PyTorch, CUDA, BF16 mixed precision |
| Tokenizers | Custom byte BPE and Hugging Face Tokenizers |
| Data | TinyStories, separate official train/validation splits |
| Optimization | AdamW, cosine schedule, warmup, gradient clipping |
| Experiments | JSONL metrics, Matplotlib, full validation evaluator |
| Interface | Gradio playground and argparse CLI |
| Quality | Pytest, GitHub Actions |

## How it was built

1. Implemented a byte-level BPE tokenizer and a small learned-position GPT baseline, then verified causal masking, loss, generation and cached inference.
2. Added RoPE, RMSNorm and SwiGLU as explicit mathematical layers. Each modern Transformer block applies pre-normalization, multi-head attention, a residual connection, gated feed-forward processing and a second residual connection.
3. Prepared complete stories from separate TinyStories splits, trained an 8,192-token tokenizer on training data only and serialized token IDs for reproducible training.
4. Trained the modern model from scratch in BF16 for 1,500 AdamW steps on an RTX 5060 Laptop GPU. Each update uses 16 sequences of 256 tokens.
5. Measured validation loss and perplexity, scored all 494,995 validation targets, benchmarked decoding, exported model weights and verified the CLI and playground.

## Modern model configuration

| Setting | Value |
| --- | ---: |
| Trainable parameters | 13,776,768 |
| Vocabulary size | 8,192 |
| Context length | 256 |
| Hidden size | 384 |
| Decoder blocks | 6 |
| Attention heads | 6 |
| SwiGLU expansion | 1,024 |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Precision | BF16 |

## Files and modules

| Path | Purpose |
| --- | --- |
| [`microgpt/model.py`](microgpt/model.py) | GPT embeddings, decoder stack, output and LM loss |
| [`microgpt/attention.py`](microgpt/attention.py) | Q/K/V projections, causal masking and cached attention |
| [`microgpt/layers.py`](microgpt/layers.py) | Rotary embeddings, RMSNorm and SwiGLU |
| [`microgpt/tokenizer.py`](microgpt/tokenizer.py) | Reference and fast BPE implementations |
| [`microgpt/trainer.py`](microgpt/trainer.py) | Training, checkpoints and validation |
| [`microgpt/generation.py`](microgpt/generation.py) | Greedy, top-k, top-p and temperature sampling |
| [`configs/`](configs/) | Tiny, small, medium and modern 14M configurations |
| [`scripts/`](scripts/) | Dataset preparation, export, plotting and benchmarking |
| [`benchmarks/`](benchmarks/) | Raw measurements, provenance and generated text |
| [`tests/`](tests/) | Regression tests for architecture and training |

## Features

- Deterministic byte-level BPE tokenizer with UTF-8 support
- Causal multi-head self-attention, pre-normalization residual blocks, learned positional embeddings and tied output weights
- AdamW training, cosine learning-rate decay, gradient clipping and CUDA mixed precision
- Checkpoints, resume support and JSONL training metrics
- Greedy, temperature, top-k and nucleus sampling with an optional KV cache
- CPU and CUDA execution
- Modern 13.78M-parameter model with RoPE, RMSNorm, SwiGLU and optional fused attention
- Fast byte-level BPE for multi-million-token corpora

## Train the 14M model

The modern profile uses a bounded subset of the official [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories), distributed under CDLA-Sharing-1.0. Train and validation are downloaded from their separate official splits; the tokenizer is learned only from the training split.

```bash
python scripts/prepare_tinystories.py --train-mib 20 --val-mib 2
python -m microgpt train --config configs/modern-14m.yaml --data data/processed/tinystories --output runs/modern-14m --device cuda
python -m microgpt evaluate --checkpoint runs/modern-14m/best.pt --data data/processed/tinystories --device cuda --full
python scripts/export_weights.py --checkpoint runs/modern-14m/best.pt --output runs/modern-14m/inference
python -m microgpt generate --checkpoint runs/modern-14m/inference/model.pt --prompt "Once upon a time"
```

This configuration processes 6,144,000 sampled training tokens over 1,500 optimizer steps. It is a compact research demonstration for English children's-story continuation. The training corpus itself and local model checkpoints are excluded from Git.

### Modern 14M results

The trained model has **13,776,768** trainable parameters. The local run used 23,310 training stories (5,011,545 tokens) and 2,502 held-out validation stories (494,996 tokens).

| Step | Train loss | Sampled validation loss | Sampled perplexity |
| ---: | ---: | ---: | ---: |
| 150 | 4.1523 | 4.1896 | 66.00 |
| 600 | 2.6609 | 2.9789 | 19.67 |
| 1050 | 2.6822 | 2.6668 | 14.39 |
| 1500 | 2.4455 | 2.5385 | 12.66 |

Full held-out validation scored 494,995 next-token targets: **loss 2.5118, perplexity 12.33**.

![Modern 14M training curves](benchmarks/modern-14m-training.png)

[Model card](MODEL_CARD.md) · [Dataset provenance](benchmarks/modern-14m-dataset.json) · [Training metrics](benchmarks/modern-14m-training.jsonl) · [Full validation](benchmarks/modern-14m-validation.json)

The exported model generated an English story continuation from a rabbit prompt ([actual sample](benchmarks/modern-14m-sample.txt)). A 128-token greedy decoding benchmark measured **51.5 tokens/s** without caching and **51.6 tokens/s** with caching. Peak CUDA allocation was 94.3 MiB and 89.6 MiB respectively. [Raw inference benchmark](benchmarks/modern-14m-inference.json).

## Quick start

Use Python 3.12. Install an appropriate PyTorch build for your CPU or CUDA device before installing the project.

```bash
git clone https://github.com/JavohirSaimov/microgpt-from-scratch.git
cd microgpt-from-scratch
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

To use the pretrained model, download `MicroGPT-14M-v0.2.0-weights.zip` from the [v0.2.0 release](https://github.com/JavohirSaimov/microgpt-from-scratch/releases/tag/v0.2.0), extract it and keep `model.pt` next to `tokenizer.json`.

```bash
python -m microgpt generate --checkpoint path/to/model.pt --prompt "Once upon a time" --tokens 120
pip install -e ".[demo]"
python app.py --checkpoint path/to/model.pt
```

Provide a UTF-8 text corpus that you have permission to use. Use a corpus large enough to produce more than the configured context length in each split.
The included `examples/corpus.txt` is an original, tiny synthetic corpus for pipeline demonstrations. It is intentionally too small for general-purpose language modeling.

```bash
python -m microgpt prepare --text examples/corpus.txt --vocab-size 512
python -m microgpt train --config configs/tiny.yaml
python -m microgpt generate --checkpoint runs/tiny/best.pt --prompt "The"
python -m microgpt evaluate --checkpoint runs/tiny/best.pt
```

To resume a run, pass `--resume runs/tiny/latest.pt` to the training command. Use the same architecture and data. The specified number of steps is the total training budget.

## Playground and charts

```bash
pip install -e ".[demo]"
python app.py --checkpoint runs/tiny/best.pt
python scripts/plot_metrics.py runs/tiny/metrics.jsonl --output training.png
python scripts/benchmark.py --checkpoint runs/tiny/best.pt
```

Example output from the trained modern model through the actual playground:

> Once upon a time, there was a little girl named Lily. She loved to play outside and play with her friends.

The playground exposes temperature, top-k, top-p and output length controls. Run it against the exported modern model with `python app.py --checkpoint runs/modern-14m/inference/model.pt`.

## Architecture

The modern architecture uses the rotary position transform on queries and keys and gated SwiGLU layers. The baseline diagram below shows the original learned-position implementation.

```mermaid
flowchart TD
  A[Text] --> B[Byte BPE]
  B --> C[Token + Position Embeddings]
  C --> D[Repeated Pre-Norm Transformer Blocks]
  D --> E[LayerNorm]
  E --> F[Tied Linear Output Head]
  F --> G[Next-token distribution]
```

| Profile | Context | Width | Layers | Heads |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 64 | 128 | 2 | 4 |
| Small | 128 | 256 | 4 | 4 |
| Medium | 256 | 384 | 6 | 6 |

The tokenizer's actual vocabulary size determines the model's vocabulary. The baseline uses learned absolute positions, so generation rebuilds the KV cache when the context window slides.

The educational BPE trainer scans the token sequence for each merge. Start with a modest corpus while experimenting with the baseline.

See [architecture and training](docs/architecture.md) for the mathematical background and experiment protocol.

## Experiments

Training records go to `runs/<experiment>/metrics.jsonl`. The evaluation command reports validation loss and perplexity. Experiment results depend on the selected corpus and hardware.

The Tiny profile completed a 300-step smoke training run on an NVIDIA GeForce RTX 5060 Laptop GPU using BF16 and the included synthetic corpus. It has 470,528 parameters.

| Step | Training loss | Validation loss | Perplexity |
| ---: | ---: | ---: | ---: |
| 50 | 5.1804 | 5.4513 | 233.07 |
| 150 | 3.6922 | 5.0794 | 160.67 |
| 250 | 3.0349 | 5.0558 | 156.93 |
| 300 | 2.9843 | 5.0684 | 158.92 |

The best observed validation loss occurred at step 250. See [the raw smoke-run metrics](benchmarks/tiny-smoke.jsonl). These results validate the pipeline on a tiny demonstration dataset.

![Tiny smoke training loss and perplexity](benchmarks/tiny-smoke.png)

In a separate 64-token greedy generation benchmark on the same GPU, the baseline reached 86.2 tokens/s without caching and 108.6 tokens/s with KV caching (about 1.26× throughput in this short run). Peak allocated CUDA memory was approximately 34.5 MB in both cases. These measurements are hardware- and workload-specific.

## Roadmap

- v0.1: baseline GPT, training, evaluation and decoding
- v0.2: RoPE, RMSNorm, SwiGLU, fast BPE and trained 14M model (complete)
- Future architecture experiments: grouped-query attention
- v0.3: parameter-efficient fine-tuning and quantization
- v1.0: Uzbek-language training, model card and published weights

## Status

Both architectures pass all 11 local automated tests. The modern 14M model completed CUDA training, full prepared validation, CLI text generation, and a Gradio end-to-end prediction check. Inference weights and tokenizer are available through the GitHub release with [SHA-256 checksums](benchmarks/modern-14m-artifact.sha256).
