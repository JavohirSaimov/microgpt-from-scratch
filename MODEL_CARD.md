---
language:
- en
tags:
- text-generation
- pytorch
- transformer
datasets:
- roneneldan/TinyStories
pipeline_tag: text-generation
---

# MicroGPT Modern 14M

MicroGPT Modern is a small decoder-only language model trained from random initialization on English synthetic children's stories. It is intended for educational experiments in language modeling and text continuation.

## Architecture

| Setting | Value |
| --- | ---: |
| Trainable parameters | 13,776,768 |
| Vocabulary | 8,192 |
| Context | 256 |
| Decoder layers | 6 |
| Width | 384 |
| Query / key-value heads | 6 / 6 |
| SwiGLU hidden width | 1,024 |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Training precision | BF16 |

## Training data

The run uses bounded prefixes of the official training and validation splits of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0). Incomplete trailing documents are discarded. The byte-level BPE vocabulary is learned only from the training stories, and beginning/end tokens are added for each document.

| Split | Complete stories | Tokens |
| --- | ---: | ---: |
| Train | 23,310 | 5,011,545 |
| Validation | 2,502 | 494,996 |

See [dataset provenance and prefix SHA-256 hashes](benchmarks/modern-14m-dataset.json). The 20 MiB and 2 MiB prefixes are smaller than the complete official dataset.

## Training

- Hardware: NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM
- 1,500 AdamW optimizer steps, batch size 16, context length 256
- 6,144,000 sampled next-token training targets
- Peak learning rate 0.0006 with warm-up and cosine decay
- Gradient clipping at norm 1.0
- Seed: 42

## Evaluation

On the complete prepared validation token stream, every next-token target was scored exactly once in non-overlapping context windows.

| Metric | Result |
| --- | ---: |
| Targets scored | 494,995 |
| Mean cross-entropy | 2.511834 |
| Perplexity | 12.3275 |

At training step 1500, the sampled validation loss was 2.538533 and perplexity was 12.6611. These sampled estimates and full validation scores use different evaluation windows.

In a 128-token greedy decoding benchmark, throughput was 51.5 tokens/s without a cache and 51.6 tokens/s with a cache. Peak CUDA allocation was 94.3 MiB and 89.6 MiB respectively. See the [inference measurements](benchmarks/modern-14m-inference.json) and [example continuation](benchmarks/modern-14m-sample.txt).

## Use

Extract the inference artifact and use the `model.pt` and `tokenizer.json` side by side with the MicroGPT repository installed.

```bash
python -m microgpt generate --checkpoint path/to/model.pt --prompt "Once upon a time" --tokens 120
python app.py --checkpoint path/to/model.pt
```

The source code is provided under the repository MIT license. The underlying dataset retains its separate CDLA-Sharing-1.0 terms.

## Limitations

The model's training domain is short English stories. It has a short context window and can produce repetitive, inconsistent or incomplete text. It has no instruction fine-tuning or factual knowledge evaluation, so it should be used for educational language-model experiments.
