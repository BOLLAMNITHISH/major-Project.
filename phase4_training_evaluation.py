"""
Phase 4: Training and Evaluation script.

Requirements covered:
1) AdamW optimizer + cross-entropy loss
2) Training loop for 20 epochs (default)
3) Classification Report + Confusion Matrix
4) Accuracy, Precision, Recall, F1-Score calculation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import callbacks

from phase1_data_preparation import create_data_generators
from phase2_pretrained_vit_architecture import CLASSES, build_pretrained_vit_sequential_classifier


def get_adamw_optimizer(learning_rate: float, weight_decay: float) -> tf.keras.optimizers.Optimizer:
    """Create AdamW optimizer with compatibility fallback."""
    try:
        return tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
    except AttributeError:
        return tf.keras.optimizers.experimental.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=30, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 4 training and evaluation.")
    parser.add_argument("--dataset_dir", type=str, default="brain_tumor_mri_dataset")
    parser.add_argument("--output_dir", type=str, default="artifacts_phase4")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        help="Freeze pre-trained ViT feature extractor during training.",
    )
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=0,
        help="Optional cap on steps per epoch (0 = use full generator length).",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=0,
        help="Optional cap on validation steps (0 = use full generator length).",
    )
    parser.add_argument(
        "--test_steps",
        type=int,
        default=0,
        help="Optional cap on test steps for prediction (0 = use full generator length).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_gen, val_gen, test_gen = create_data_generators(
        dataset_dir=args.dataset_dir,
        image_size=(224, 224),
        batch_size=args.batch_size,
    )

    model = build_pretrained_vit_sequential_classifier(
        num_classes=len(CLASSES),
        freeze_backbone=args.freeze_backbone,
    )

    optimizer = get_adamw_optimizer(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",  # Cross-Entropy
        metrics=["accuracy"],
    )

    cbs = [
        callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,  # Default: 20
        steps_per_epoch=(args.steps_per_epoch or None),
        validation_steps=(args.validation_steps or None),
        callbacks=cbs,
        verbose=1,
    )

    # Ensure test generator starts from first sample for consistent metrics
    test_gen.reset()
    probs = model.predict(
        test_gen,
        steps=(args.test_steps or None),
        verbose=1,
    )
    y_pred = np.argmax(probs, axis=1)
    if args.test_steps:
        # For partial predictions, align y_true to the predicted subset.
        n = probs.shape[0]
        y_true = test_gen.classes[:n]
    else:
        y_true = test_gen.classes

    class_names = [name for name, _ in sorted(test_gen.class_indices.items(), key=lambda x: x[1])]

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"[METRIC] Accuracy : {acc:.4f}")
    print(f"[METRIC] Precision: {precision:.4f}")
    print(f"[METRIC] Recall   : {recall:.4f}")
    print(f"[METRIC] F1-Score : {f1:.4f}")

    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print("\n[Classification Report]\n")
    print(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("[Confusion Matrix]\n", cm)

    # Save outputs
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    np.savetxt(output_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    save_confusion_matrix_plot(cm, class_names, output_dir / "confusion_matrix.png")

    # Save a compact metrics summary file
    metrics_summary = (
        f"accuracy={acc:.6f}\n"
        f"precision_weighted={precision:.6f}\n"
        f"recall_weighted={recall:.6f}\n"
        f"f1_weighted={f1:.6f}\n"
        f"epochs_trained={len(history.history.get('loss', []))}\n"
    )
    (output_dir / "metrics_summary.txt").write_text(metrics_summary, encoding="utf-8")
    model.save(output_dir / "final_model.keras")

    print(f"[OK] Saved artifacts to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
