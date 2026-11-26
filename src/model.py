"""Model definition, training helpers, persistence and evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers

if __package__:
    from .preprocessing import IMG_SIZE
else:
    from preprocessing import IMG_SIZE

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODEL_NAME = "plant_disease_model"


# --------------------------------------------------------------------------- #
# Architecture
# --------------------------------------------------------------------------- #
def build_model(num_classes: int, img_size=IMG_SIZE, dropout=0.3, l2=1e-4,
                augment: bool = True, dense_units: int = 256) -> tf.keras.Model:
    """MobileNetV2 (ImageNet pre-trained) + regularised classification head.

    Augmentation and rescaling are layers INSIDE the model:
      * augmentation is only active during training,
      * rescaling means inference code only has to feed raw 0-255 pixels.
    """
    inputs = layers.Input(shape=(*img_size, 3), name="image")
    x = inputs
    if augment:
        x = layers.RandomFlip("horizontal_and_vertical")(x)
        x = layers.RandomRotation(0.1)(x)
        x = layers.RandomZoom(0.1)(x)
        x = layers.RandomContrast(0.1)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale")(x)  # -> [-1, 1] for MobileNetV2

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*img_size, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)  # keep BatchNorm in inference mode

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")


def build_baseline_cnn(num_classes: int, img_size=IMG_SIZE) -> tf.keras.Model:
    """Vanilla CNN trained from scratch: the BASELINE to beat. No augmentation, dropout or L2."""
    inputs = layers.Input(shape=(*img_size, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="rescale")(inputs)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        ax = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("Backbone not found in model")


def unfreeze_top(model: tf.keras.Model, n_layers: int = 40) -> None:
    """Unfreeze the last `n_layers` of the backbone for fine-tuning (BatchNorm stays frozen)."""
    try:
        base = get_base_model(model)
    except ValueError:  # plain CNN (no backbone): train everything
        model.trainable = True
        return
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def compile_model(model: tf.keras.Model, lr: float = 1e-3) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_acc")],
    )


def get_callbacks(patience: int = 3):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                             patience=max(1, patience - 1), min_lr=1e-7, verbose=1),
    ]


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_artifacts(model, class_names, models_dir=MODELS_DIR, name=MODEL_NAME):
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "keras": models_dir / f"{name}.keras",
        "h5": models_dir / f"{name}.h5",
        "classes": models_dir / "class_names.json"
    }

    # 1. Save the primary model in native Keras format
    model.save(paths["keras"])
    print(f"[OK] Keras model saved: {paths['keras']}")

    # 2. Save class names
    paths["classes"].write_text(
        json.dumps(list(class_names), indent=2)
    )

    # 3. Attempt H5 as secondary format, gracefully bypassing serialization warnings
    try:
        model.save(paths["h5"])
        print(f"[OK] H5 model saved: {paths['h5']}")
    except Exception as exc:
        print(f"[WARNING] H5 saving skipped: {exc}")

    return paths


def load_artifacts(models_dir=MODELS_DIR, name=MODEL_NAME):
    models_dir = Path(models_dir)
    keras_file = models_dir / f"{name}.keras"
    h5_file = models_dir / f"{name}.h5"

    # Always prioritize loading the native .keras format, avoiding corrupted H5 structures
    if keras_file.exists():
        path = keras_file
    elif h5_file.exists():
        path = h5_file
    else:
        raise FileNotFoundError("No trained model found.")

    model = tf.keras.models.load_model(
        path,
        compile=False
    )

    class_names = json.loads(
        (models_dir / "class_names.json").read_text()
    )

    return model, class_names


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def collect_predictions(model, ds):
    """Single pass over a dataset -> (y_true, y_pred, y_prob). Safe for shuffled datasets."""
    y_true, y_prob = [], []
    for x, y in ds:
        y_prob.append(model.predict(x, verbose=0))
        y_true.append(y.numpy())
    y_prob = np.concatenate(y_prob)
    return np.concatenate(y_true), y_prob.argmax(axis=1), y_prob


def full_metrics(y_true, y_pred, y_prob, num_classes: int) -> dict:
    """Accuracy, log-loss, macro precision/recall/F1 and top-3 accuracy."""
    from sklearn.metrics import log_loss, precision_recall_fscore_support

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    top3 = float(np.mean([t in np.argsort(pr)[-3:] for t, pr in zip(y_true, y_prob)]))
    return {"accuracy": float(np.mean(y_true == y_pred)),
            "loss": float(log_loss(y_true, y_prob, labels=list(range(num_classes)))),
            "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f1), "top3_acc": top3}


def evaluate_model(model, ds) -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    y_true, y_pred, _ = collect_predictions(model, ds)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision_macro": float(p),
            "recall_macro": float(r), "f1_macro": float(f1), "n_samples": int(len(y_true))}


# --------------------------------------------------------------------------- #
# Retraining (transfer learning from the previously trained custom model)
# --------------------------------------------------------------------------- #
def retrain_model(model, train_ds, val_ds=None, epochs=3, lr=1e-5, unfreeze_layers=20):
    """Fine-tune an already-trained model on new data with a small learning rate."""
    unfreeze_top(model, unfreeze_layers)
    compile_model(model, lr)
    callbacks = get_callbacks(patience=2) if val_ds is not None else []
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
