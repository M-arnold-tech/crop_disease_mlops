"""Data acquisition and preprocessing utilities for the Plant Disease classifier.

Used by the notebook, the retraining pipeline, and the prediction service so that
training and inference always see identically-prepared images.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------- #
# Data acquisition
# --------------------------------------------------------------------------- #
def download_dataset() -> str:
    """Download the New Plant Diseases dataset from Kaggle (cached by kagglehub)."""
    import kagglehub

    return kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")


def find_dataset_dirs(root: str | Path) -> tuple[Path, Path]:
    """Locate the `train` and `valid` class folders anywhere under `root`."""
    root = Path(root)

    def _find(name: str) -> Path:
        for p in sorted(root.rglob(name)):
            if p.is_dir() and any(c.is_dir() for c in p.iterdir()):
                return p
        raise FileNotFoundError(f"Could not find a '{name}' folder with class sub-folders under {root}")

    return _find("train"), _find("valid")


def list_classes(train_dir: str | Path) -> list[str]:
    return sorted(d.name for d in Path(train_dir).iterdir() if d.is_dir())


def count_images(directory: str | Path) -> int:
    return sum(1 for p in Path(directory).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


# --------------------------------------------------------------------------- #
# tf.data pipelines
# --------------------------------------------------------------------------- #
def _make_ds(directory, class_names, img_size, batch_size, shuffle=True,
             validation_split=None, subset=None, seed=SEED):
    return tf.keras.utils.image_dataset_from_directory(
        str(directory),
        labels="inferred",
        label_mode="int",
        class_names=list(class_names),
        image_size=img_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        validation_split=validation_split,
        subset=subset,
    )


def load_datasets(train_dir, valid_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """Return (train_ds, val_ds, test_ds, class_names).

    The Kaggle `valid` folder is split 50/50 (fixed seed, disjoint) into a
    validation set (used for early stopping / LR scheduling) and a held-out
    test set (used ONLY for the final evaluation).
    """
    class_names = list_classes(train_dir)
    train_ds = _make_ds(train_dir, class_names, img_size, batch_size, shuffle=True)
    val_ds = _make_ds(valid_dir, class_names, img_size, batch_size, True, 0.5, "training")
    test_ds = _make_ds(valid_dir, class_names, img_size, batch_size, True, 0.5, "validation")
    return (train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE),
            test_ds.prefetch(AUTOTUNE), class_names)


def load_uploaded_dataset(upload_dir, class_names, img_size=IMG_SIZE,
                          batch_size=BATCH_SIZE, validation_split=0.2):
    """Build datasets from user-uploaded data organised as upload_dir/<class_name>/*.jpg.

    Labels are re-mapped to the ORIGINAL model's class indices, so a retrained model
    stays compatible with the existing class list even if only a few classes are uploaded.
    Returns (train_ds, val_ds_or_None, n_images).
    """
    upload_dir = Path(upload_dir)
    present = sorted(d.name for d in upload_dir.iterdir() if d.is_dir() and count_images(d) > 0)
    if not present:
        raise ValueError(f"No class folders with images found in {upload_dir}")
    unknown = [c for c in present if c not in class_names]
    if unknown:
        raise ValueError(f"Unknown class folder(s) {unknown}. Folder names must match the model's classes.")

    mapping = tf.constant([class_names.index(c) for c in present], dtype=tf.int32)

    def remap(x, y):
        return x, tf.gather(mapping, y)

    n = count_images(upload_dir)
    if n >= 10 and validation_split:
        train = _make_ds(upload_dir, present, img_size, batch_size, True, validation_split, "training")
        val = _make_ds(upload_dir, present, img_size, batch_size, True, validation_split, "validation")
        return (train.map(remap, AUTOTUNE).prefetch(AUTOTUNE),
                val.map(remap, AUTOTUNE).prefetch(AUTOTUNE), n)
    train = _make_ds(upload_dir, present, img_size, batch_size, True)
    return train.map(remap, AUTOTUNE).prefetch(AUTOTUNE), None, n


# --------------------------------------------------------------------------- #
# Single-image preprocessing (inference)
# --------------------------------------------------------------------------- #
def load_image_for_prediction(source, img_size=IMG_SIZE) -> np.ndarray:
    """Accepts a path, raw bytes, a file-like object or a PIL image.

    Returns a float32 array of shape (1, H, W, 3) with pixel values in [0, 255].
    Rescaling to [-1, 1] happens INSIDE the saved model, so no extra step is needed.
    """
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, Path)):
        img = Image.open(source)
    elif hasattr(source, "read"):
        img = Image.open(io.BytesIO(source.read()))
    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")
    img = img.convert("RGB").resize(img_size, Image.BILINEAR)
    return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)


def save_upload(upload_dir, label, filename, content: bytes) -> Path:
    """Persist one uploaded training image to upload_dir/<label>/<filename>."""
    if __package__:
        from .data_cleaning import is_valid_image_bytes
    else:
        from data_cleaning import is_valid_image_bytes

    ok, err = is_valid_image_bytes(content)
    if not ok:
        raise ValueError(f"Rejected '{filename}': not a readable image ({err})")
    folder = Path(upload_dir) / label
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / Path(filename).name
    dest.write_bytes(content)
    return dest
