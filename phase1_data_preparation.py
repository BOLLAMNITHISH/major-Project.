"""
Phase 1: Environment and Data Preparation for Brain Tumor Classification.

This script provides:
1) Dataset directory structure creation
2) Data loading utilities
3) Preprocessing and augmentation for MRI images:
   - Resize to 224x224
   - Normalize pixel values to [0, 1]
   - Augmentation: rotation, flipping, zoom
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

from tensorflow.keras.preprocessing.image import ImageDataGenerator


CLASSES = ["Glioma", "Meningioma", "Pituitary", "No_Tumor"]


def create_dataset_structure(base_dir: str | Path) -> None:
    """
    Create a clean dataset folder template:

    base_dir/
      train/{Glioma,Meningioma,Pituitary,No_Tumor}
      val/{Glioma,Meningioma,Pituitary,No_Tumor}
      test/{Glioma,Meningioma,Pituitary,No_Tumor}
    """
    base_dir = Path(base_dir)
    splits = ["train", "val", "test"]

    for split in splits:
        for class_name in CLASSES:
            class_dir = base_dir / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

    print(f"[OK] Dataset folder structure is ready at: {base_dir.resolve()}")


def create_data_generators(
    dataset_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
):
    """
    Build training, validation, and test generators from directory structure.
    """
    dataset_dir = Path(dataset_dir)
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,          # Normalize to [0, 1]
        rotation_range=20,            # Rotation augmentation
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,              # Zoom augmentation
        horizontal_flip=True,         # Flipping augmentation
        vertical_flip=False,
        fill_mode="nearest",
    )

    eval_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0
    )

    train_generator = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=True,
    )

    val_generator = eval_datagen.flow_from_directory(
        directory=str(val_dir),
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=False,
    )

    test_generator = eval_datagen.flow_from_directory(
        directory=str(test_dir),
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASSES,
        shuffle=False,
    )

    print("[INFO] Class index mapping:", train_generator.class_indices)
    return train_generator, val_generator, test_generator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1 data setup for brain tumor classification."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="brain_tumor_mri_dataset",
        help="Base directory containing train/val/test folders.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for data generators.",
    )
    parser.add_argument(
        "--init_structure",
        action="store_true",
        help="Create dataset directory structure if it does not exist.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.init_structure:
        create_dataset_structure(args.dataset_dir)

    train_gen, val_gen, test_gen = create_data_generators(
        dataset_dir=args.dataset_dir,
        image_size=(224, 224),
        batch_size=args.batch_size,
    )

    print(
        f"[READY] Train batches: {len(train_gen)}, "
        f"Val batches: {len(val_gen)}, Test batches: {len(test_gen)}"
    )


if __name__ == "__main__":
    main()
