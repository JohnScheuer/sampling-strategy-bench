import time
import math
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import SamplingConfig, BenchmarkConfig, ModelConfig, REAL_PROMPTS
from src.sampler import greedy_sample, top_k_sample, top_p_sample, min_p_sample
from src.beam import beam_search
from src.quality import type_token_ratio, repetition_rate, compute_perplexity


def _load_model(model_cfg: ModelConfig, device: str):
    print(f"  Loading {model_cfg.name}...")
    tok = AutoTokenizer.from_pretrained(model_cfg.hf_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.hf_name, torch_dtype=torch.float16
    ).to(device).eval()
    return model, tok


def _strategy_label(cfg: SamplingConfig) -> str:
    if cfg.strategy == "greedy":  return "greedy"
    if cfg.strategy == "top_k":   return f"top_k(k={cfg.top_k})"
    if cfg.strategy == "top_p":   return f"top_p(p={cfg.top_p})"
    if cfg.strategy == "min_p":   return f"min_p(p={cfg.min_p})"
    if cfg.strategy == "beam":    return f"beam(n={cfg.num_beams})"
    return cfg.strategy


@torch.no_grad()
def _run_one_trial(
    model, tokenizer, cfg, prompt_ids, output_len, device
):
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    if cfg.strategy == "beam":
        ev_s.record()
        out, _ = beam_search(
            model=model,
            input_ids=prompt_ids[:1],
            num_beams=cfg.num_beams,
            max_new_tokens=output_len,
            early_stopping=cfg.beam_early_stop,
            eos_token_id=tokenizer.eos_token_id,
            device=device,
        )
        ev_e.record()
        torch.cuda.synchronize()

        prompt_len   = prompt_ids.shape[1]
        gen_ids      = out[0, prompt_len:].cpu().tolist()
        elapsed_ms   = ev_s.elapsed_time(ev_e)
        n_tokens     = max(len(gen_ids), 1)
        full_seq     = out[:, :prompt_len + len(gen_ids)]

    else:
        current = prompt_ids[:1]
        past    = None
        gen_ids = []

        ev_s.record()
        for _ in range(output_len):
            out_m  = model(current, past_key_values=past, use_cache=True)
            logits = out_m.logits[:, -1, :]
            past   = out_m.past_key_values

            if cfg.strategy == "greedy":
                tok = greedy_sample(logits)
            elif cfg.strategy == "top_k":
                tok = top_k_sample(logits, k=cfg.top_k, temperature=cfg.temperature)
            elif cfg.strategy == "top_p":
                tok = top_p_sample(logits, p=cfg.top_p, temperature=cfg.temperature)
            elif cfg.strategy == "min_p":
                tok = min_p_sample(logits, min_p=cfg.min_p, temperature=cfg.temperature)
            else:
                raise ValueError(cfg.strategy)

            gen_ids.append(tok[0].item())
            current = tok.unsqueeze(-1)

        ev_e.record()
        torch.cuda.synchronize()
        elapsed_ms = ev_s.elapsed_time(ev_e)
        n_tokens   = output_len

        full_seq = torch.cat([
            prompt_ids[:1],
            torch.tensor([gen_ids], device=device, dtype=torch.long)
        ], dim=1)

    ppl     = compute_perplexity(model, full_seq)
    ttr     = type_token_ratio(gen_ids)
    rep     = repetition_rate(gen_ids, n=3)

    return {
        "elapsed_ms":   elapsed_ms,
        "ms_per_token": elapsed_ms / n_tokens,
        "gen_ids":      gen_ids,
        "ppl":          ppl,
        "ttr":          ttr,
        "rep_rate":     rep,
        "n_tokens":     n_tokens,
    }


def run_sampling_strategy(
    model, tokenizer, cfg, bench, batch_size, output_len, device, seed
):
    ms_list   = []
    ppl_list  = []
    ttr_list  = []
    rep_list  = []

    # use real prompts, cycling through them
    prompts = REAL_PROMPTS

    for trial in range(bench.warmup_trials + bench.n_trials):
        prompt_text = prompts[trial % len(prompts)]
        enc = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_ids = enc["input_ids"]

        result = _run_one_trial(
            model, tokenizer, cfg, prompt_ids, output_len, device
        )

        if trial >= bench.warmup_trials:
            ms_list.append(result["ms_per_token"])
            if not math.isnan(result["ppl"]):
                ppl_list.append(result["ppl"])
            ttr_list.append(result["ttr"])
            rep_list.append(result["rep_rate"])

    return {
        "strategy":            cfg.strategy,
        "temperature":         cfg.temperature,
        "top_k":               cfg.top_k,
        "top_p":               cfg.top_p,
        "min_p":               cfg.min_p,
        "num_beams":           cfg.num_beams,
        "batch_size":          batch_size,
        "output_len":          output_len,
        "ms_per_token_mean":   np.mean(ms_list),
        "ms_per_token_median": np.median(ms_list),
        "ms_per_token_p99":    np.percentile(ms_list, 99),
        "ttr_mean":            np.mean(ttr_list),
        "rep_rate_mean":       np.mean(rep_list),
        "ppl_mean":            np.mean(ppl_list) if ppl_list else float("nan"),
    }


def run_all(model_cfg, strategies, bench, device="cuda"):
    model, tokenizer = _load_model(model_cfg, device)
    rows = []

    total = len(strategies) * len(bench.batch_sizes) * len(bench.output_lens)
    done  = 0

    for cfg in strategies:
        for batch_size in bench.batch_sizes:
            for output_len in bench.output_lens:
                done += 1
                label = _strategy_label(cfg)
                print(
                    f"  [{done}/{total}] {label:<22} bs={batch_size} o={output_len}",
                    end=" ... ", flush=True
                )
                try:
                    r = run_sampling_strategy(
                        model, tokenizer, cfg, bench,
                        batch_size, output_len, device, bench.seed
                    )
                    r["model"] = model_cfg.name
                    rows.append(r)
                    print(
                        f"ms/tok={r['ms_per_token_mean']:.3f}  "
                        f"ttr={r['ttr_mean']:.3f}  "
                        f"ppl={r['ppl_mean']:.1f}  "
                        f"rep={r['rep_rate_mean']:.3f}"
                    )
                except Exception as e:
                    print(f"FAILED: {e}")

    del model
    torch.cuda.empty_cache()
    return rows
