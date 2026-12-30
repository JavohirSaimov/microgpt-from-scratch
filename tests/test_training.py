import torch
from microgpt.config import GPTConfig
from microgpt.dataset import prepare_text
from microgpt.trainer import TrainConfig, load_model, train


def test_training_and_resume(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("The small language model learns patterns.\n" * 80, encoding="utf-8")
    data, output = tmp_path / "data", tmp_path / "run"
    prepare_text(corpus, data, 258)
    model = GPTConfig(context_length=8, embedding_dim=16, layers=1, heads=2, dropout=0)
    config = TrainConfig(steps=1, batch_size=2, eval_interval=1, eval_batches=1)
    train(model, config, data, output, "cpu")
    checkpoint = output / "latest.pt"
    assert checkpoint.exists()
    _, state = load_model(checkpoint, "cpu")
    assert state["step"] == 1
    config.steps = 2
    train(model, config, data, output, "cpu", resume=checkpoint)
    _, state = load_model(checkpoint, "cpu")
    assert state["step"] == 2
