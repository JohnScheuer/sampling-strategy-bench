# sampling-strategy-bench

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)
![GPU](https://img.shields.io/badge/GPU-RTX%202070-76B900.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A latency and quality benchmark for five autoregressive decoding strategies:
greedy, top-k, top-p (nucleus), min-p, and beam search.

Measures three dimensions on real GPU hardware with real model weights:

  - Latency: ms per token, slowdown vs greedy
  - Diversity: type-token ratio, repetition rate
  - Quality: perplexity under the generating model

For full methodology and design decisions see design.md.

---

## The core question

How much does the choice of sampling strategy cost in latency,
and what does each strategy buy in terms of output diversity and quality?

---

## Results

Hardware: RTX 2070
Models: GPT-2 (124M), GPT-2 Medium (355M)

Combined summary across both models:

  Strategy          ms/tok   slow     TTR      PPL  RepRate
  ---------------------------------------------------------
  greedy             9.191  1.00x   0.337      3.0    0.430
  top_k(k=10)        9.512  1.03x   0.586      7.8    0.055
  top_k(k=50)        9.540  1.04x   0.662     13.7    0.031
  top_p(p=0.8)       9.748  1.06x   0.654     13.5    0.019
  top_p(p=0.95)      9.734  1.06x   0.724     28.1    0.010
  min_p(p=0.1)       9.976  1.09x   0.549      6.5    0.096
  min_p(p=0.05)     10.399  1.13x   0.604      8.0    0.046
  beam(n=2)         10.641  1.16x   0.332     11.0    0.194
  beam(n=4)         11.523  1.25x   0.240     12.0    0.210
  beam(n=8)         12.466  1.36x   0.218     12.8    0.259

---

## Key findings

Stochastic sampling is effectively free in latency terms.
  Top-k, top-p, and min-p add only 3-13% overhead over greedy.
  Strategy choice should be driven by output quality, not cost.

Greedy decoding degenerates in long sequences.
  RepRate=0.430 at output_len=256. 43% of trigrams repeat.
  Greedy is locally optimal per token but catastrophic for long text.

Top-p(0.95) nearly eliminates repetition at 1.06x overhead.
  RepRate drops from 0.430 to 0.010.
  Best choice for open-ended generation.

top_k(k=10) is the best latency-quality sweet spot.
  1.03x overhead, RepRate drops 8x vs greedy, PPL=7.8.
  Best choice when output must be conservative and fast.

Min-p achieves better perplexity than top-k at similar diversity.
  min_p(0.1): PPL=6.5 vs top_k(k=50): PPL=13.7.
  Min-p adapts vocabulary size dynamically to model confidence.

Beam search is Pareto-dominated by stochastic strategies.
  Slower, less diverse, and more repetition-prone than nucleus sampling.
  Not appropriate for open-ended text generation.

The Pareto frontier: greedy -> top_k(k=10) -> top_p(0.95).
  Beam search lies inside the frontier on all measured axes.

---

## Repository structure

sampling-strategy-bench/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── sampler.py
│   ├── beam.py
│   ├── quality.py
│   ├── benchmark.py
│   └── analysis.py
├── results/
├── plots/
├── LICENSE
├── design.md
├── README.md
├── requirements.txt
└── run.py

---

## Quickstart

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run.py

Outputs:

  results/results.csv
  results/summary.txt
  plots/latency_GPT-2_124M.png
  plots/tradeoff_triangle_GPT-2_124M.png
  plots/beam_cost_GPT-2_124M.png

---

## Practical recommendations

For open-ended generation: top_p(0.9-0.95)
  Near-zero repetition, maximum diversity, 6% latency overhead.

For conservative quality-first generation: top_k(k=10)
  3% latency overhead, 8x repetition reduction vs greedy.

For adaptive quality without top-k tuning: min_p(0.05-0.1)
  Better PPL than top-k at similar diversity.

Avoid greedy for long outputs: RepRate exceeds 40%.

Avoid beam search for open-ended tasks: dominated on all quality metrics.

---

## License

MIT License. See LICENSE for details.

---

## Author

Joao Felipe De Souza
2026