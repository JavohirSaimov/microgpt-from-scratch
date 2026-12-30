import torch


def sample(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling parameters.")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits.float() / temperature
    if top_k:
        threshold = logits.topk(min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p < 1:
        values, indices = logits.sort(descending=True)
        remove = values.softmax(dim=-1).cumsum(dim=-1) > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        logits = torch.full_like(logits, float("-inf")).scatter(
            -1, indices, values.masked_fill(remove, float("-inf"))
        )
    return torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)


@torch.inference_mode()
def generate(model, tokens, max_new_tokens=100, temperature=1.0, top_k=0,
             top_p=1.0, eos_token=None, use_cache=True, generator=None):
    if max_new_tokens < 0 or tokens.ndim != 2 or tokens.size(1) == 0:
        raise ValueError("Expected nonempty batched tokens and nonnegative generation length.")
    was_training = model.training
    model.eval()
    cache = None
    context = model.config.context_length
    finished = torch.zeros(tokens.size(0), dtype=torch.bool, device=tokens.device)
    try:
        for _ in range(max_new_tokens):
            if use_cache and cache is not None and cache[0][0].size(2) < context:
                current = tokens[:, -1:]
            else:
                cache = None
                current = tokens[:, -context:]
            logits, _, cache = model(current, cache=cache, use_cache=use_cache)
            next_token = sample(logits[:, -1], temperature, top_k, top_p, generator)
            if eos_token is not None:
                next_token = torch.where(finished[:, None], eos_token, next_token)
                finished |= next_token[:, 0] == eos_token
            tokens = torch.cat((tokens, next_token), dim=1)
            if bool(finished.all()):
                break
        return tokens
    finally:
        model.train(was_training)
