"""
Phase 2: Core architecture with a pre-trained Vision Transformer (ViT).

What this file provides:
1) Pre-trained ViT backbone for feature extraction
2) 16x16 patch-based transformer processing with positional encoding (inside ViT)
3) Sequential classifier head for 4-class brain tumor prediction
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

try:
    from transformers import TFViTModel, ViTConfig
    HAS_TF_VIT = True
except Exception:
    TFViTModel = None
    ViTConfig = None
    HAS_TF_VIT = False


CLASSES = ["Glioma", "Meningioma", "Pituitary", "No_Tumor"]
PRETRAINED_MODEL_NAME = "google/vit-base-patch16-224-in21k"


def _build_fallback_vit_backbone(inputs: tf.Tensor) -> tf.Tensor:
    """
    Fallback ViT-like feature extractor when TFViTModel is unavailable.
    Keeps patch_size=16 and transformer MHSA blocks so the pipeline remains runnable.
    """
    patch_size = 16
    projection_dim = 64
    num_heads = 4
    transformer_layers = 4
    transformer_units = [128, 64]
    image_size = 224
    num_patches = (image_size // patch_size) ** 2

    # Patchify using Conv2D (kernel=stride=patch_size), then flatten to tokens.
    x = layers.Conv2D(
        filters=projection_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding="valid",
        name="fallback_patch_projection",
    )(inputs)
    x = layers.Reshape((num_patches, projection_dim), name="fallback_patch_tokens")(x)

    # Projection + positional encoding
    positions = tf.range(start=0, limit=num_patches, delta=1)
    pos_embed = layers.Embedding(num_patches, projection_dim, name="fallback_pos_embedding")(
        positions
    )
    # Ensure positional embeddings broadcast across batch: (1, tokens, dim)
    pos_embed = layers.Lambda(lambda t: tf.expand_dims(t, axis=0), name="fallback_pos_broadcast")(
        pos_embed
    )
    encoded = layers.Add(name="fallback_add_pos")([x, pos_embed])

    for _ in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded)
        attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1, x1)
        x2 = layers.Add()([attn, encoded])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = layers.Dense(transformer_units[0], activation=tf.nn.gelu)(x3)
        x3 = layers.Dropout(0.1)(x3)
        x3 = layers.Dense(transformer_units[1], activation=tf.nn.gelu)(x3)
        x3 = layers.Dropout(0.1)(x3)
        encoded = layers.Add()([x3, x2])

    # CLS-style global representation via average pooling over tokens
    features = layers.GlobalAveragePooling1D()(encoded)
    return features


def build_pretrained_vit_sequential_classifier(
    num_classes: int = 4,
    freeze_backbone: bool = True,
) -> tf.keras.Model:
    """
    Build a pre-trained ViT + sequential classifier model.

    Notes:
    - The selected backbone uses patch_size=16 by design.
    - Patch embedding + positional encoding + MHSA transformer encoder blocks
      are handled internally by the pre-trained ViT architecture.
    """
    # Input MRI image tensor in [0, 1] with size 224x224x3
    inputs = layers.Input(shape=(224, 224, 3), name="mri_image")

    # Convert to channels-first for TFViTModel and standardize for pre-trained weights.
    x = layers.Rescaling(255.0, name="to_0_255")(inputs)
    x = layers.Lambda(
        lambda t: tf.transpose(t, [0, 3, 1, 2]), name="to_channels_first"
    )(x)

    if HAS_TF_VIT:
        # Load pre-trained ViT backbone:
        # - patch_size=16 (16x16 patches)
        # - positional embeddings
        # - transformer encoder with MHSA
        vit_backbone = TFViTModel.from_pretrained(PRETRAINED_MODEL_NAME)
        vit_backbone.trainable = not freeze_backbone
        vit_outputs = vit_backbone(pixel_values=x, training=False)
        token_embeddings = vit_outputs.last_hidden_state
        # Use CLS token as high-level global representation
        cls_token = layers.Lambda(lambda t: t[:, 0], name="cls_token")(token_embeddings)
    else:
        # Keep execution compatible with environments where transformers drops TF models.
        print(
            "[WARN] TFViTModel unavailable in current transformers build. "
            "Using a ViT-like TensorFlow fallback (patch16 + positional encoding + MHSA)."
        )
        cls_token = _build_fallback_vit_backbone(inputs)

    # Sequential classifier head
    classifier = models.Sequential(
        [
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="sequential_classifier",
    )

    outputs = classifier(cls_token)
    model = models.Model(inputs=inputs, outputs=outputs, name="pretrained_vit_classifier")
    return model


def print_architecture_details() -> None:
    """
    Print key architecture details from ViT config for verification.
    """
    print("[ViT Backbone]")
    if HAS_TF_VIT and ViTConfig is not None:
        cfg = ViTConfig.from_pretrained(PRETRAINED_MODEL_NAME)
        print(f"- Model: {PRETRAINED_MODEL_NAME}")
        print(f"- Patch size: {cfg.patch_size}x{cfg.patch_size}")
        print(f"- Hidden size: {cfg.hidden_size}")
        print(f"- Transformer layers: {cfg.num_hidden_layers}")
        print(f"- Attention heads: {cfg.num_attention_heads}")
    else:
        print("- Model: TensorFlow fallback ViT-like encoder")
        print("- Patch size: 16x16")
        print("- Transformer layers: 4")
        print("- Attention heads: 4")


if __name__ == "__main__":
    print_architecture_details()
    model = build_pretrained_vit_sequential_classifier(
        num_classes=len(CLASSES),
        freeze_backbone=True,
    )
    model.summary()
