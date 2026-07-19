from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    name:    str
    hf_name: str


@dataclass
class SamplingConfig:
    strategy:        str
    temperature:     float = 1.0
    top_k:           int   = 50
    top_p:           float = 0.9
    min_p:           float = 0.05
    num_beams:       int   = 4
    beam_early_stop: bool  = True


@dataclass
class BenchmarkConfig:
    batch_sizes:   List[int]   = field(default_factory=lambda: [1, 4, 8])
    output_lens:   List[int]   = field(default_factory=lambda: [64, 256])
    prompt_len:    int         = 32
    n_trials:      int         = 5
    warmup_trials: int         = 2
    seed:          int         = 42


MODELS = {
    "gpt2": ModelConfig(
        name="GPT-2 (124M)",
        hf_name="gpt2",
    ),
    "gpt2-medium": ModelConfig(
        name="GPT-2 Medium (355M)",
        hf_name="gpt2-medium",
    ),
}

# Prompts reais em inglês — contexto coerente para o modelo
REAL_PROMPTS = [
    "The history of artificial intelligence began in the",
    "Scientists have recently discovered that the human brain",
    "In the field of computer science, one of the most important",
    "The economic impact of climate change has been studied",
    "Modern machine learning systems are capable of",
    "The development of large language models has transformed",
    "Research in quantum computing suggests that within",
    "The relationship between language and thought has long",
]

STRATEGIES = [
    SamplingConfig(strategy="greedy"),
    SamplingConfig(strategy="top_k",  temperature=1.0, top_k=50),
    SamplingConfig(strategy="top_k",  temperature=1.0, top_k=10),
    SamplingConfig(strategy="top_p",  temperature=1.0, top_p=0.95),
    SamplingConfig(strategy="top_p",  temperature=1.0, top_p=0.80),
    SamplingConfig(strategy="min_p",  temperature=1.0, min_p=0.05),
    SamplingConfig(strategy="min_p",  temperature=1.0, min_p=0.10),
    SamplingConfig(strategy="beam",   num_beams=2),
    SamplingConfig(strategy="beam",   num_beams=4),
    SamplingConfig(strategy="beam",   num_beams=8),
]
