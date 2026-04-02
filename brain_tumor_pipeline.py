"""
Unified Brain Tumor Pipeline (Phases 1-5).

Phases covered:
1) Environment & data preparation
2) Pre-trained ViT architecture setup
3) Sequential classifier head setup
4) Training & evaluation
5) Optimization & comparison analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from phase1_data_preparation import CLASSES, create_data_generators, create_dataset_structure
from phase2_pretrained_vit_architecture import (
    build_pretrained_vit_sequential_classifier,
    print_architecture_details,
)
from phase3_sequential_classifier_head import build_sequential_classifier_head
from phase4_training_evaluation import main as phase4_main
from phase5_optimization_comparison import main as phase5_main


def _count_images_in_dir(dir_path: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if not dir_path.exists():
        return 0
    count = 0
    for p in dir_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            count += 1
    return count


def validate_dataset(dataset_dir: str) -> None:
    """
    Validate that the dataset directory contains images for each split/class.
    Raises ValueError with a clear message if anything is missing/empty.
    """
    base = Path(dataset_dir)
    splits = ["train", "val", "test"]

    missing_dirs: list[Path] = []
    empty_dirs: list[tuple[Path, int]] = []

    total_images = 0
    per_split_totals: dict[str, int] = {}

    for split in splits:
        split_total = 0
        for class_name in CLASSES:
            d = base / split / class_name
            if not d.exists():
                missing_dirs.append(d)
                continue
            n = _count_images_in_dir(d)
            split_total += n
            total_images += n
            if n == 0:
                empty_dirs.append((d, n))
        per_split_totals[split] = split_total

    if missing_dirs or total_images == 0:
        lines = ["Dataset validation failed."]
        lines.append(f"- Dataset dir: {base.resolve()}")
        # Heuristic hint for common Kaggle brain tumor dataset layouts.
        if (base / "Training").exists() or (base / "Testing").exists():
            lines.append(
                "- Hint: your dataset appears to use `Training/` and `Testing/` folders. "
                "This pipeline expects `train/`, `val/`, `test/` with class folders "
                f"named exactly: {CLASSES}."
            )
        if missing_dirs:
            lines.append("- Missing folders:")
            for d in missing_dirs[:20]:
                lines.append(f"  - {d}")
            if len(missing_dirs) > 20:
                lines.append(f"  - ... and {len(missing_dirs) - 20} more")
        lines.append("- Image counts by split:")
        for split in splits:
            lines.append(f"  - {split}: {per_split_totals.get(split, 0)}")
        lines.append(
            "Fix: put images into "
            f"`{dataset_dir}/train|val|test/{{{', '.join(CLASSES)}}}`."
        )
        raise ValueError("\n".join(lines))

    if empty_dirs:
        # Allow some classes to be empty in some splits (rare), but warn strongly.
        print("[WARN] Some class folders are empty. Training may fail or metrics may be invalid.")
        for d, _ in empty_dirs[:12]:
            print(f"  - Empty: {d}")
        if len(empty_dirs) > 12:
            print(f"  - ... and {len(empty_dirs) - 12} more empty folders")


def prepare_dataset_from_training_testing(
    dataset_dir: str,
    val_split: float = 0.15,
) -> None:
    """
    Convert common dataset layout:
      dataset_dir/Training/{glioma,meningioma,notumor,pituitary}
      dataset_dir/Testing/{glioma,meningioma,notumor,pituitary}
    into pipeline layout:
      dataset_dir/train|val|test/{Glioma,Meningioma,Pituitary,No_Tumor}

    This copies files (does not delete originals).
    """
    import random
    import shutil

    base = Path(dataset_dir)
    training = base / "Training"
    testing = base / "Testing"
    if not training.exists() or not testing.exists():
        return

    src_to_dst = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "pituitary": "Pituitary",
        "notumor": "No_Tumor",
    }
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def list_images(d: Path):
        if not d.exists():
            return []
        return [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in img_exts]

    # Create dirs
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            (base / split / cls).mkdir(parents=True, exist_ok=True)

    random.seed(42)

    # Training -> train/val
    for src_cls, dst_cls in src_to_dst.items():
        imgs = list_images(training / src_cls)
        random.shuffle(imgs)
        cut = int(len(imgs) * (1.0 - val_split))
        train_imgs = imgs[:cut]
        val_imgs = imgs[cut:]

        for p in train_imgs:
            dst = base / "train" / dst_cls / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
        for p in val_imgs:
            dst = base / "val" / dst_cls / p.name
            if not dst.exists():
                shutil.copy2(p, dst)

    # Testing -> test
    for src_cls, dst_cls in src_to_dst.items():
        imgs = list_images(testing / src_cls)
        for p in imgs:
            dst = base / "test" / dst_cls / p.name
            if not dst.exists():
                shutil.copy2(p, dst)

    print("[OK] Prepared train/val/test splits from Training/Testing folders.")


def run_phase1(dataset_dir: str, batch_size: int, init_structure: bool) -> None:
    print("\n=== Phase 1: Environment & Data Preparation ===")
    if init_structure:
        create_dataset_structure(dataset_dir)
    train_gen, val_gen, test_gen = create_data_generators(
        dataset_dir=dataset_dir,
        image_size=(224, 224),
        batch_size=batch_size,
    )
    print(
        f"[READY] Train batches: {len(train_gen)}, "
        f"Val batches: {len(val_gen)}, Test batches: {len(test_gen)}"
    )


def run_phase2_phase3(model_out: Path, freeze_backbone: bool) -> None:
    print("\n=== Phase 2: Build Pre-trained ViT ===")
    print_architecture_details()
    model = build_pretrained_vit_sequential_classifier(
        num_classes=len(CLASSES),
        freeze_backbone=freeze_backbone,
    )
    model.summary()

    print("\n=== Phase 3: Sequential Classifier Head ===")
    # ViT-base CLS embedding size is typically 768.
    head = build_sequential_classifier_head(input_dim=768)
    head.summary()

    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)
    print(f"[OK] Saved initialized ViT model to: {model_out.resolve()}")


def run_phase4_with_args(args) -> None:
    print("\n=== Phase 4: Training & Evaluation ===")
    # Delegate to phase4 script behavior by patching CLI-like args.
    import sys

    original_argv = sys.argv[:]
    try:
        sys.argv = [
            "phase4_training_evaluation.py",
            "--dataset_dir",
            args.dataset_dir,
            "--output_dir",
            args.phase4_output_dir,
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--learning_rate",
            str(args.learning_rate),
            "--weight_decay",
            str(args.weight_decay),
        ]
        if args.freeze_backbone:
            sys.argv.append("--freeze_backbone")
        if getattr(args, "steps_per_epoch", 0):
            sys.argv += ["--steps_per_epoch", str(args.steps_per_epoch)]
        if getattr(args, "validation_steps", 0):
            sys.argv += ["--validation_steps", str(args.validation_steps)]
        if getattr(args, "test_steps", 0):
            sys.argv += ["--test_steps", str(args.test_steps)]
        phase4_main()
    finally:
        sys.argv = original_argv


def run_phase5_with_args(args) -> None:
    print("\n=== Phase 5: Optimization & Comparison ===")
    import sys

    original_argv = sys.argv[:]
    try:
        sys.argv = [
            "phase5_optimization_comparison.py",
            "--metrics_file",
            str(Path(args.phase4_output_dir) / "metrics_summary.txt"),
            "--output_dir",
            args.phase5_output_dir,
        ]
        phase5_main()
    finally:
        sys.argv = original_argv


def parse_args():
    parser = argparse.ArgumentParser(description="Run unified Brain Tumor pipeline.")
    parser.add_argument("--dataset_dir", type=str, default="brain_tumor_mri_dataset")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--init_structure", action="store_true")
    parser.add_argument(
        "--auto_prepare_splits",
        action="store_true",
        help="If dataset has Training/Testing folders, auto-create train/val/test splits.",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.15,
        help="Validation split ratio when auto-preparing from Training/Testing (default: 0.15).",
    )
    parser.add_argument("--phase4_output_dir", type=str, default="artifacts_phase4")
    parser.add_argument("--phase5_output_dir", type=str, default="artifacts_phase5")
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=0,
        help="Optional cap on steps per epoch for Phase 4 (0 = full).",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=0,
        help="Optional cap on validation steps for Phase 4 (0 = full).",
    )
    parser.add_argument(
        "--test_steps",
        type=int,
        default=0,
        help="Optional cap on test steps for Phase 4 predictions (0 = full).",
    )
    parser.add_argument(
        "--model_init_out",
        type=str,
        default="artifacts_pipeline/initialized_vit_model.keras",
    )

    parser.add_argument("--skip_phase1", action="store_true")
    parser.add_argument("--skip_phase2_phase3", action="store_true")
    parser.add_argument("--skip_phase4", action="store_true")
    parser.add_argument("--skip_phase5", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(42)

    # Validate before training to avoid cryptic "length 0" errors.
    if not args.skip_phase4:
        if args.auto_prepare_splits:
            prepare_dataset_from_training_testing(args.dataset_dir, val_split=args.val_split)
        validate_dataset(args.dataset_dir)

    if not args.skip_phase1:
        run_phase1(
            dataset_dir=args.dataset_dir,
            batch_size=args.batch_size,
            init_structure=args.init_structure,
        )

    if not args.skip_phase2_phase3:
        run_phase2_phase3(
            model_out=Path(args.model_init_out),
            freeze_backbone=args.freeze_backbone,
        )

    if not args.skip_phase4:
        run_phase4_with_args(args)

    if not args.skip_phase5:
        run_phase5_with_args(args)

    print("\n[DONE] Unified pipeline execution finished.")


if __name__ == "__main__":
    main()
