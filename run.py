import torch
import pandas as pd
from src.config import MODELS, STRATEGIES, BenchmarkConfig
from src.benchmark import run_all
from src.analysis import run_analysis


def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return

    device = "cuda"
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print()

    bench = BenchmarkConfig()
    all_rows = []

    for model_key, model_cfg in MODELS.items():
        print(f"\n{'='*60}")
        print(f"Model: {model_cfg.name}")
        print(f"{'='*60}")

        rows = run_all(
            model_cfg=model_cfg,
            strategies=STRATEGIES,
            bench=bench,
            device=device,
        )
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)

    print("\n=== Analysis ===")
    run_analysis(df)

    print("\nDone.")


if __name__ == "__main__":
    main()
