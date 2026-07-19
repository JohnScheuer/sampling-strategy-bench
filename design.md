# Design Document — sampling-strategy-bench

## Overview

This project benchmarks five decoding strategies for autoregressive text
generation across three dimensions: latency, output diversity, and output
quality. It runs on real GPU hardware with real language model weights and
real English text prompts.

The central question is:

  How much does the choice of sampling strategy cost in latency,
  and what does each strategy buy in terms of diversity and quality?

---

## Motivation

Every LLM serving system exposes sampling parameters to the user:
temperature, top-k, top-p, num_beams. The choice of strategy affects
both the compute cost of generation and the character of the output.

Two common misconceptions in practice:

  Misconception 1: stochastic sampling is significantly slower than greedy.
  Reality: top-k, top-p, and min-p add only 3-13% overhead on RTX 2070.

  Misconception 2: beam search produces better quality text.
  Reality: beam search is slower, less diverse, and more repetition-prone
  than nucleus sampling, on the metrics measured in this benchmark.

This benchmark quantifies both claims on real hardware.

---

## Strategies benchmarked

### Greedy decoding
Select the highest-probability token at each step.
Deterministic. No randomness. Maximum local confidence, minimum diversity.
Prone to repetition loops in long sequences.

### Top-k sampling
At each step, sample from the top-k highest probability tokens.
Controls vocabulary size explicitly. Independent of the probability distribution.
k=10 is a good conservative default. k=50 increases diversity.

### Top-p (nucleus) sampling
At each step, sample from the smallest set of tokens whose cumulative
probability exceeds p. Vocabulary size adapts to the distribution.
When the model is confident, the vocabulary shrinks. When uncertain, it expands.
p=0.95 maximizes diversity. p=0.80 is a moderate setting.

### Min-p sampling
At each step, keep tokens whose probability is at least min_p * max_token_prob.
Like top-p but anchored to the mode of the distribution rather than cumulative mass.
More adaptive to low-confidence positions. Reference: min-p paper (2024).

### Beam search
Maintain a set of num_beams candidate sequences at each step.
Select the globally highest-probability sequence. Deterministic.
Exponentially more expensive than greedy. Trades latency for search breadth.

---

## Metrics

### Latency: ms per token
Measured via CUDA events around the full generation loop.
Reported as mean, median, and p99 across trials.
Normalized to greedy baseline as slowdown factor.

### Diversity: type-token ratio (TTR)
TTR = unique tokens / total generated tokens.
Higher TTR means more lexical variety.
Measured on the generated sequence only, not the prompt.

### Quality: perplexity (PPL)
Perplexity of the full sequence (prompt + generation) under the model.
Lower PPL means the model assigns higher probability to the text.
For stochastic strategies, higher PPL is expected and does not mean
lower quality in an absolute sense — it reflects sampling from lower-
probability regions of the distribution.

### Degeneracy: repetition rate
Fraction of n-grams (n=3) that appear more than once in the generated text.
High repetition rate indicates the model is looping or stuck.
Greedy decoding is the most prone to repetition in long sequences.

---

## Design decisions

### Real prompts instead of random token ids
Earlier versions of this benchmark used random token ids as prompts.
This produces incoherent context that inflates perplexity artificially
and produces misleading comparisons across strategies.
The final version uses 8 real English sentence starters covering
science, technology, and general knowledge domains.

### Per-token timing via CUDA events
The timing loop uses torch.cuda.Event for precise GPU-side measurement.
This excludes Python overhead and measures the actual kernel execution time.

### Batch size sweep
Batch sizes 1, 4, and 8 are tested to show how strategies interact
with batching. Beam search does not benefit from larger batch sizes
because its beam expansion is sequential.

### Output length sweep
Output lengths 64 and 256 are tested. Repetition rate and TTR diverge
significantly between short and long outputs, especially for greedy.

### Perplexity interpretation
PPL is computed on the full sequence (prompt + generation) under the same
model used for generation. For stochastic strategies, PPL will be higher
than for greedy because they generate less probable tokens by design.
The PPL-diversity tradeoff is the fundamental measurement of this benchmark.

---

## Key findings

1. Stochastic sampling adds 3-13% latency overhead over greedy.
   Strategy choice should be driven by quality and diversity requirements,
   not by compute cost. The latency difference is negligible in practice.

2. Greedy decoding degenerates in long sequences.
   RepRate=0.430 at output_len=256. 43% of trigrams are repeated.
   Greedy is locally optimal per token but globally catastrophic for long text.

3. Top-p(0.95) nearly eliminates repetition at negligible cost.
   RepRate drops from 0.430 to 0.010. Overhead is 1.06x over greedy.
   Top-p is the best strategy for open-ended generation.

4. Min-p achieves better perplexity than top-k at similar diversity.
   min_p(0.1): PPL=6.5 vs top_k(k=50): PPL=13.7.
   Min-p adapts the vocabulary size to the model's local confidence.

5. top_k(k=10) is the best latency-quality sweet spot.
   1.03x overhead, RepRate drops 8x vs greedy, PPL=7.8.
   Best choice when quality is constrained and output must be conservative.

6. Beam search is Pareto-dominated by stochastic strategies.
   Slower (1.16-1.36x), less diverse (TTR 0.218-0.332),
   more repetition-prone (RepRate 0.194-0.259).
   Beam search is not appropriate for open-ended text generation.

7. The Pareto frontier runs from greedy to top-p:
   greedy -> top_k(k=10) -> top_p(0.95)
   Beam search lies inside the Pareto frontier on all axes.

---

## Limitations

This benchmark does not measure:

  - Semantic quality or human preference
  - Task-specific accuracy (summarization, translation, QA)
  - Effect of temperature on sampling behavior
  - Interaction between top-k and temperature
  - Very long sequences (>512 tokens)
  - Batched beam search efficiency
  - Real serving throughput under concurrent requests

Perplexity under the generating model is a proxy for quality, not a
ground truth. Human evaluation would be required to make strong claims
about output quality.

---

## Author

Joao Felipe De Souza
2026