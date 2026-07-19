"""
Sampling strategy implementations.
Each function takes logits [B, vocab] and returns next token ids [B].
"""
import torch
import torch.nn.functional as F
import math


def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    return logits.argmax(dim=-1)


def top_k_sample(
    logits:      torch.Tensor,
    k:           int   = 50,
    temperature: float = 1.0,
) -> torch.Tensor:
    logits = logits / max(temperature, 1e-8)
    if k > 0:
        values, _ = torch.topk(logits, min(k, logits.size(-1)))
        threshold = values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def top_p_sample(
    logits:      torch.Tensor,
    p:           float = 0.9,
    temperature: float = 1.0,
) -> torch.Tensor:
    logits = logits / max(temperature, 1e-8)
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # remove tokens once cumulative prob exceeds p
    sorted_mask = cumprobs - F.softmax(sorted_logits, dim=-1) > p
    sorted_logits[sorted_mask] = float("-inf")

    # scatter back
    logits_filtered = torch.zeros_like(logits).scatter_(
        dim=-1, index=sorted_idx, src=sorted_logits
    )
    probs = F.softmax(logits_filtered, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def min_p_sample(
    logits:      torch.Tensor,
    min_p:       float = 0.05,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Min-p sampling: keep tokens with prob >= min_p * max_prob.
    Reference: min-p sampling paper (2024).
    """
    logits = logits / max(temperature, 1e-8)
    probs  = F.softmax(logits, dim=-1)
    max_probs = probs.max(dim=-1, keepdim=True).values
    threshold = min_p * max_probs
    logits = logits.masked_fill(probs < threshold, float("-inf"))
    probs  = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
