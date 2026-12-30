import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from .config import GPTConfig
from .dataset import TokenDataset
from .model import GPT
from .tokenizer import BPETokenizer


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 16
    learning_rate: float = 0.0003
    warmup_steps: int = 100
    eval_interval: int = 100
    eval_batches: int = 10
    seed: int = 42
    precision: str = "auto"


def select_device(value="auto"):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else value)


def learning_rate(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    return config.learning_rate * (0.1 + 0.9 * (1 + math.cos(math.pi * min(progress, 1))) / 2)


@torch.no_grad()
def evaluate(model, dataset, batch_size, num_batches, device, seed=0):
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    losses = []
    try:
        for _ in range(num_batches):
            x, y = dataset.batch(batch_size, device, generator)
            _, loss, _ = model(x, y)
            losses.append(loss.item())
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


@torch.no_grad()
def evaluate_full(model, dataset, batch_size, device):
    """Score every next-token target once using non-overlapping context windows."""
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive.")
    was_training = model.training
    model.eval()
    tokens = dataset.tokens
    context = dataset.context_length
    full_windows = (tokens.numel() - 1) // context
    windows = tokens[:full_windows * context + 1].unfold(0, context + 1, context)
    total_loss = 0.0
    total_targets = 0
    try:
        for batch in windows.split(batch_size):
            x, y = batch[:, :-1].to(device), batch[:, 1:].to(device)
            _, loss, _ = model(x, y)
            total_loss += loss.item() * y.numel()
            total_targets += y.numel()
        tail = tokens[full_windows * context:]
        if tail.numel() > 1:
            x, y = tail[:-1].unsqueeze(0).to(device), tail[1:].unsqueeze(0).to(device)
            _, loss, _ = model(x, y)
            total_loss += loss.item() * y.numel()
            total_targets += y.numel()
    finally:
        model.train(was_training)
    return total_loss / total_targets, total_targets


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device), state


def train(model_config, train_config, data_dir, output_dir, device="auto", resume=None):
    device = select_device(device)
    data_dir, output = Path(data_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(data_dir / "tokenizer.json")
    model_config.vocab_size = tokenizer.vocab_size
    if min(train_config.steps, train_config.batch_size, train_config.eval_interval,
           train_config.eval_batches) < 1 or train_config.learning_rate <= 0:
        raise ValueError("Training steps, batch size, evaluation counts and learning rate must be positive.")
    torch.manual_seed(train_config.seed)
    generator = torch.Generator().manual_seed(train_config.seed)
    train_data = TokenDataset(torch.load(data_dir / "train.pt", weights_only=True), model_config.context_length)
    val_data = TokenDataset(torch.load(data_dir / "val.pt", weights_only=True), model_config.context_length)
    model = GPT(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)
    precision = train_config.precision
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    if precision not in ("fp32", "fp16", "bf16") or (device.type != "cuda" and precision != "fp32"):
        raise ValueError("Mixed precision requires CUDA.")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start = 0
    best_val = float("inf")
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if GPTConfig(**state["model_config"]) != model_config:
            raise ValueError("Checkpoint architecture does not match configuration.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start, best_val = state["step"], state["best_val"]
    tokenizer.save(output / "tokenizer.json")
    print(f"Training on {device} with {model.parameter_count():,} parameters ({precision})")
    mode = "a" if resume else "w"
    with (output / "metrics.jsonl").open(mode, encoding="utf-8") as metrics:
        for step in range(start, train_config.steps):
            begin = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step, train_config)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = train_data.batch(train_config.batch_size, device, generator)
            with torch.amp.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
                _, loss, _ = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if (step + 1) % train_config.eval_interval == 0 or step + 1 == train_config.steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - begin
                val_loss = evaluate(model, val_data, train_config.batch_size,
                                    train_config.eval_batches, device)
                row = {"step": step + 1, "train_loss": loss.item(), "val_loss": val_loss,
                       "perplexity": math.exp(min(val_loss, 80)), "learning_rate": lr,
                       "tokens_per_second": x.numel() / max(elapsed, 1e-9)}
                print(json.dumps(row), flush=True)
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                improved = val_loss < best_val
                best_val = min(best_val, val_loss)
                state = {"model_config": asdict(model_config), "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                         "step": step + 1, "best_val": best_val, "generator": generator.get_state(),
                         "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
                path = output / "latest.pt"
                temporary = path.with_suffix(".tmp")
                torch.save(state, temporary)
                temporary.replace(path)
                if improved:
                    torch.save(state, output / "best.pt")
    return model
