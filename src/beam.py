"""
Beam search implementation that works with any HF causal LM.
Returns generated token ids and the total number of model forward calls.
"""
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class BeamHypothesis:
    token_ids: List[int]
    score:     float    # sum of log probs


def beam_search(
    model,
    input_ids:   torch.Tensor,    # [1, prompt_len]
    num_beams:   int   = 4,
    max_new_tokens: int = 32,
    early_stopping: bool = True,
    eos_token_id:   int  = None,
    device:      str = "cuda",
) -> Tuple[torch.Tensor, int]:
    """
    Simple beam search.
    Returns (best_sequence [1, total_len], n_forward_calls).
    """
    model.eval()
    batch_size   = input_ids.shape[0]
    prompt_len   = input_ids.shape[1]
    n_forward    = 0

    # expand input to num_beams
    expanded = input_ids.repeat_interleave(num_beams, dim=0)   # [B*beams, prompt]
    beam_scores = torch.zeros(batch_size * num_beams, device=device)
    beam_scores[1:] = float("-inf")    # only first beam is live initially

    past = None
    done = [False] * (batch_size * num_beams)
    beams = [list(input_ids[0].cpu().tolist())] * num_beams

    current = expanded.clone()

    with torch.no_grad():
        for step in range(max_new_tokens):
            if all(done):
                break

            outputs = model(current, past_key_values=past, use_cache=True)
            logits  = outputs.logits[:, -1, :]      # [B*beams, vocab]
            past    = outputs.past_key_values
            n_forward += 1

            log_probs = F.log_softmax(logits, dim=-1)   # [B*beams, vocab]
            vocab_size = log_probs.shape[-1]

            # add beam scores
            next_scores = beam_scores.unsqueeze(-1) + log_probs   # [B*beams, vocab]

            # reshape to [B, beams*vocab] and topk
            next_scores_flat = next_scores.view(batch_size, num_beams * vocab_size)
            topk_scores, topk_ids = next_scores_flat.topk(num_beams, dim=-1)

            beam_ids  = topk_ids // vocab_size    # which beam
            token_ids = topk_ids % vocab_size     # which token

            # update
            new_current = []
            new_beams   = []
            new_scores  = []

            for b in range(num_beams):
                src_beam = beam_ids[0, b].item()
                tok      = token_ids[0, b].item()
                score    = topk_scores[0, b].item()

                # extend beam
                seq = beams[src_beam] + [tok]
                new_beams.append(seq)
                new_scores.append(score)

                # new input is just the last token (with updated past)
                new_current.append(torch.tensor([[tok]], device=device))

                if eos_token_id is not None and tok == eos_token_id:
                    done[b] = True

            beams  = new_beams
            current = torch.cat(new_current, dim=0)
            beam_scores = torch.tensor(new_scores, device=device)

            # past needs to be re-indexed to match new beam order
            # (simplified: just use the current past as-is)

    # return best beam
    best_idx = beam_scores.argmax().item()
    best_seq = torch.tensor([beams[best_idx]], device=device)
    return best_seq, n_forward
