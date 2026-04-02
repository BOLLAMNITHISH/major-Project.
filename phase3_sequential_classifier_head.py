"""
Phase 3: Sequential classifier head for ViT features.

Architecture:
1) Dense (ReLU)
2) Dropout (0.5)
3) Dense (SoftMax, 4 classes)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


CLASS_NAMES = ["Glioma", "Meningioma", "No_Tumor", "Pituitary"]


def build_sequential_classifier_head(
    input_dim: int,
    hidden_units: int = 256,
    dropout_rate: float = 0.5,
    class_names: list[str] | None = None,
) -> tf.keras.Model:
    """
    Build a sequential classifier head that follows ViT feature extraction.

    Args:
        input_dim: Feature dimension from ViT (e.g., CLS token size).
        hidden_units: Units in the hidden Dense layer.
        dropout_rate: Dropout rate to reduce overfitting.
        class_names: Ordered class names for output probabilities.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    num_classes = len(class_names)

    head = models.Sequential(
        [
            layers.Input(shape=(input_dim,), name="vit_features"),
            layers.Dense(hidden_units, activation="relu", name="dense_relu"),
            layers.Dropout(dropout_rate, name="dropout_0_5"),
            layers.Dense(num_classes, activation="softmax", name="class_probs"),
        ],
        name="sequential_classifier_head",
    )
    return head


if __name__ == "__main__":
    classifier_head = build_sequential_classifier_head(input_dim=768)
    classifier_head.summary()
