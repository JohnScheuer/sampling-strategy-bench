"""
Quality metrics for generated text.
"""
import math
import torch
import torch.nn.functional as F
from collections import Counter


def type_token_ratio(token_ids: list) -> float:
    """Lexical diversity: unique / total."""
    if not token_ids:
        return 0.0
    return len(set(token_ids)) / len(token_ids)


def repetition_rate(token_ids: list, n: int = 3) -> float:
    """Fraction of n-grams that are repeated at least once."""
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(1 for c in counts.values() if c > 1)
    return repeated / max(len(counts), 1)


@torch.no_grad()
def compute_perplexity(model, generated_ids: torch.Tensor) -> float:
    """
    Compute perplexity of generated sequence under the model.
    generated_ids: [1, seq_len]
    """
    if generated_ids.shape[1] < 2:
        return float("nan")

    outputs = model(generated_ids)
    logits  = outputs.logits[:, :-1, :]             # [1, T-1, V]
    targets = generated_ids[:, 1:]                   # [1, T-1]

    log_probs = F.log_softmax(logits, dim=-1)        # [1, T-1, V]
    token_log_probs = log_probs.gather(
        dim=-1, index=targets.unsqueeze(-1)
    ).squeeze(-1)                                     # [1, T-1]

    avg_nll = -token_log_probs.mean().item()
    ppl     = math.exp(min(avg_nll, 20))
    return ppl


@torch.no_grad()
def compute_mean_logprob(model, generated_ids: torch.Tensor) -> float:
    """
    Mean log-probability per token under the model.
    Higher = model assigns higher probability to the text.
    """
    if generated_ids.shape[1] < 2:
        return float("nan")

    outputs = model(generated_ids)
    logits  = outputs.logits[:, :-1, :]
    targets = generated_ids[:, 1:]

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(
        dim=-1, index=targets.unsqueeze(-1)
    ).squeeze(-1)

    return token_log_probs.mean().item()
