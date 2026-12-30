import pytest
import torch
from microgpt.config import GPTConfig
from microgpt.generation import generate
from microgpt.layers import RMSNorm, RotaryEmbedding, SwiGLU
from microgpt.model import GPT
from microgpt.tokenizer import BPETokenizer, FastBPETokenizer
from microgpt.dataset import TokenDataset
from microgpt.trainer import evaluate_full


def test_modern_layers():
    x = torch.randn(2, 5, 16)
    normalized = RMSNorm(16)(x)
    torch.testing.assert_close(normalized.square().mean(-1), torch.ones(2, 5), atol=1e-5, rtol=1e-5)
    q = torch.randn(2, 4, 5, 8)
    qr, kr = RotaryEmbedding(8)(q, q, 3)
    torch.testing.assert_close(q.square().sum(-1), qr.square().sum(-1))
    torch.testing.assert_close(qr, kr)
    output = SwiGLU(16, 32, 0)(x)
    assert output.shape == x.shape
    output.sum().backward()


@pytest.mark.parametrize("fused", [False, True])
def test_modern_causality_and_cache(fused):
    config = GPTConfig(vocab_size=32, context_length=8, embedding_dim=16, layers=2, heads=4,
                       dropout=0, architecture="modern", ffn_hidden_dim=32, fused_attention=fused)
    model = GPT(config).eval()
    tokens = torch.randint(0, 32, (2, 6))
    logits, loss, _ = model(tokens, tokens)
    assert torch.isfinite(loss)
    loss.backward()
    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 32
    torch.testing.assert_close(logits[:, :4], model(changed)[0][:, :4])
    cached = generate(model, tokens, 10, temperature=0, use_cache=True)
    uncached = generate(model, tokens, 10, temperature=0, use_cache=False)
    assert torch.equal(cached, uncached)


def test_fast_tokenizer(tmp_path):
    docs = ["Once upon a time.", "Salom, O‘zbekcha 🌍!"] * 20
    tokenizer = FastBPETokenizer.train(docs, 300)
    assert tokenizer.decode(tokenizer.encode(docs[1], bos=True, eos=True)) == docs[1]
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    assert BPETokenizer.load(path).encode(docs[0]) == tokenizer.encode(docs[0])
    assert tokenizer.encode_documents(docs[:2]).count(tokenizer.EOS) == 2


def test_medium_parameter_count():
    config = GPTConfig(architecture="modern", ffn_hidden_dim=1024)
    assert 13_500_000 < GPT(config).parameter_count() < 14_500_000


def test_full_validation_counts_tail():
    config = GPTConfig(vocab_size=16, context_length=4, embedding_dim=8, layers=1, heads=2, dropout=0)
    model = GPT(config).eval()
    tokens = torch.arange(11)
    dataset = TokenDataset(tokens, 4)
    loss, targets = evaluate_full(model, dataset, 2, "cpu")
    expected = 0.0
    for offset in (0, 4, 8):
        window = tokens[offset:offset + 5]
        expected += model(window[:-1][None, :], window[1:][None, :])[1].item() * (len(window) - 1)
    assert targets == 10
    assert loss == pytest.approx(expected / targets)
