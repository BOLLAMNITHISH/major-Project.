"""
Phase 5: Optimization and comparison analysis.

This script:
1) Reviews current ViT metrics from Phase 4 artifacts.
2) Checks whether target accuracy (99%) is reached.
3) Suggests ViT fine-tuning strategies if below target.
4) Compares ViT against baseline CNN models:
   - VGG16: 98.00%
   - Xception: 98.03%
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TARGET_ACCURACY = 0.99
BASELINES = {
    "VGG16": 0.98,
    "Xception": 0.9803,
}


def read_metrics(metrics_file: Path) -> dict[str, float]:
    """
    Parse metrics_summary.txt produced by phase4_training_evaluation.py.
    Expected format:
      accuracy=...
      precision_weighted=...
      recall_weighted=...
      f1_weighted=...
      epochs_trained=...
    """
    if not metrics_file.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_file}")

    metrics: dict[str, float] = {}
    for line in metrics_file.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        try:
            metrics[key.strip()] = float(value.strip())
        except ValueError:
            continue
    return metrics


def recommend_vit_tuning(current_accuracy: float) -> list[str]:
    """
    Return prioritized tuning recommendations based on distance to target.
    """
    gap = TARGET_ACCURACY - current_accuracy

    base_recs = [
        "Unfreeze the top ViT encoder blocks and fine-tune with a lower LR (e.g., 1e-5).",
        "Use discriminative learning rates: lower LR for ViT backbone, higher LR for classifier head.",
        "Increase input regularization carefully: keep augmentation realistic for MRI (small rotations/zoom only).",
        "Tune AdamW weight decay in [1e-5, 5e-4] and enable cosine decay with warmup.",
        "Increase effective batch size (or gradient accumulation) for smoother optimization.",
        "Run k-fold cross-validation to reduce split variance and confirm robustness.",
        "Apply class weighting or focal loss if confusion matrix shows minority class errors.",
        "Use test-time augmentation (TTA) to improve final inference stability.",
    ]

    if gap <= 0:
        return ["Target reached. Focus on stability: cross-validation, calibration, and external validation set."]
    if gap <= 0.01:
        return base_recs[:5]
    if gap <= 0.03:
        return base_recs[:7]
    return base_recs


def build_comparison_table(vit_accuracy: float) -> pd.DataFrame:
    rows = [
        {"Model": "ViT-based (Current)", "Accuracy": vit_accuracy},
        {"Model": "VGG16 (Baseline)", "Accuracy": BASELINES["VGG16"]},
        {"Model": "Xception (Baseline)", "Accuracy": BASELINES["Xception"]},
        {"Model": "Target", "Accuracy": TARGET_ACCURACY},
    ]
    df = pd.DataFrame(rows)
    df["Accuracy(%)"] = (df["Accuracy"] * 100).round(2)
    return df[["Model", "Accuracy(%)"]]


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 5 optimization and comparison analysis.")
    parser.add_argument(
        "--metrics_file",
        type=str,
        default="artifacts_phase4/metrics_summary.txt",
        help="Path to metrics summary file from Phase 4.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="artifacts_phase5",
        help="Directory to save comparison outputs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    metrics_path = Path(args.metrics_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = read_metrics(metrics_path)
    current_accuracy = metrics.get("accuracy", 0.0)

    print(f"[INFO] Current ViT Accuracy: {current_accuracy * 100:.2f}%")
    print(f"[INFO] Target Accuracy     : {TARGET_ACCURACY * 100:.2f}%")

    if current_accuracy >= TARGET_ACCURACY:
        print("[STATUS] Target met (>=99%).")
    else:
        print("[STATUS] Target not met (<99%). Recommended tuning:")
        for idx, rec in enumerate(recommend_vit_tuning(current_accuracy), start=1):
            print(f"  {idx}. {rec}")

    comparison_df = build_comparison_table(current_accuracy)
    print("\n[Model Comparison]")
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)

    analysis_lines = [
        f"current_vit_accuracy={current_accuracy:.6f}",
        f"target_accuracy={TARGET_ACCURACY:.6f}",
        f"vgg16_baseline={BASELINES['VGG16']:.6f}",
        f"xception_baseline={BASELINES['Xception']:.6f}",
    ]
    (output_dir / "phase5_summary.txt").write_text("\n".join(analysis_lines), encoding="utf-8")
    print(f"\n[OK] Saved Phase 5 outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
