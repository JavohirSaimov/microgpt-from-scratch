import torch
from microgpt.config import GPTConfig
from microgpt.model import GPT
from microgpt.generation import generate


def model():
    return GPT(GPTConfig(vocab_size=32, context_length=8, embedding_dim=16,
                         layers=2, heads=4, dropout=0)).eval()


def test_loss_and_causality():
    net = model()
    x = torch.randint(0, 32, (2, 6))
    logits, loss, _ = net(x, x)
    assert logits.shape == (2, 6, 32)
    assert torch.isfinite(loss)
    loss.backward()
    changed = x.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 32
    torch.testing.assert_close(logits[:, :4], net(changed)[0][:, :4])


def test_cache_and_context_rollover():
    net = model()
    x = torch.randint(0, 32, (1, 5))
    cached = generate(net, x, 12, temperature=0, use_cache=True)
    regular = generate(net, x, 12, temperature=0, use_cache=False)
    assert torch.equal(cached, regular)
