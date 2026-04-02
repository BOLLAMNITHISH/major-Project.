"""
Phase 2: ViT + Sequential Classifier training pipeline.

This script:
1) Loads MRI data generators from phase1_data_preparation.py
2) Builds a Vision Transformer-style model
3) Trains with ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
4) Evaluates on test set
5) Saves model and training curves
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from phase1_data_preparation import CLASSES, create_data_generators


class Patches(layers.Layer):
    """Split image into non-overlapping patches."""

    def __init__(self, patch_size: int, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config


class PatchEncoder(layers.Layer):
    """Project patches and add positional embeddings."""

    def __init__(self, num_patches: int, projection_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)

    def get_config(self):
        config = super().get_config()
        config.update({"num_patches": self.num_patches})
        return config


def mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = layers.Dense(units, activation=tf.nn.gelu)(x)
        x = layers.Dropout(dropout_rate)(x)
    return x


def build_vit_sequential_classifier(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    patch_size: int = 16,
    projection_dim: int = 64,
    transformer_layers: int = 8,
    num_heads: int = 4,
    transformer_units: Tuple[int, int] = (128, 64),
    mlp_head_units: Tuple[int, int] = (256, 128),
    num_classes: int = 4,
):
    """
    Create a ViT backbone with a sequential dense classifier head.
    """
    image_size = input_shape[0]
    num_patches = (image_size // patch_size) ** 2

    inputs = layers.Input(shape=input_shape)
    patches = Patches(patch_size)(inputs)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(patches)

    # Transformer encoder blocks
    for _ in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1, x1)
        x2 = layers.Add()([attention_output, encoded_patches])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = mlp(x3, hidden_units=transformer_units, dropout_rate=0.1)
        encoded_patches = layers.Add()([x3, x2])

    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    representation = layers.Flatten()(representation)
    representation = layers.Dropout(0.3)(representation)

    # Sequential classifier head
    logits = layers.Dense(mlp_head_units[0], activation="relu")(representation)
    logits = layers.Dropout(0.3)(logits)
    logits = layers.Dense(mlp_head_units[1], activation="relu")(logits)
    logits = layers.Dropout(0.2)(logits)
    outputs = layers.Dense(num_classes, activation="softmax")(logits)

    model = models.Model(inputs=inputs, outputs=outputs, name="vit_sequential_classifier")
    return model


def plot_training_curves(history, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(history.history.get("accuracy", []), label="Train Accuracy")
    plt.plot(history.history.get("val_accuracy", []), label="Val Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=150)
    plt.close()

    # Loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(history.history.get("loss", []), label="Train Loss")
    plt.plot(history.history.get("val_loss", []), label="Val Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2: Train ViT + Sequential classifier for brain tumor MRI."
    )
    parser.add_argument("--dataset_dir", type=str, default="brain_tumor_mri_dataset")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--output_dir", type=str, default="artifacts")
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

    model = build_vit_sequential_classifier(
        input_shape=(224, 224, 3),
        num_classes=len(CLASSES),
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    cbs = [
        callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_vit_model.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=cbs,
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
    print(f"[RESULT] Test Loss: {test_loss:.4f}")
    print(f"[RESULT] Test Accuracy: {test_accuracy * 100:.2f}%")

    final_model_path = output_dir / "final_vit_model.keras"
    model.save(final_model_path)
    print(f"[OK] Saved final model to: {final_model_path.resolve()}")

    plot_training_curves(history, output_dir)
    print(f"[OK] Saved training plots in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
