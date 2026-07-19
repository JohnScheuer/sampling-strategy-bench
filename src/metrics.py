import numpy as np
import pandas as pd


def compute_summary(df: pd.DataFrame) -> dict:
    greedy = df[df["strategy"] == "greedy"]["ms_per_token_mean"].mean()

    out = {}
    for strategy in df["strategy"].unique():
        sub = df[df["strategy"] == strategy]
        out[strategy] = {
            "ms_per_token_mean":   sub["ms_per_token_mean"].mean(),
            "ms_per_token_median": sub["ms_per_token_median"].mean(),
            "ttr_mean":            sub["ttr_mean"].mean(),
            "slowdown_vs_greedy":  sub["ms_per_token_mean"].mean() / max(greedy, 1e-9),
        }
    return out
