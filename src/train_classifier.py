from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from brisc_utils import DEFAULT_DATA_DIR, build_cnn_batch, ensure_reports_dir, load_manifest, write_json

IMAGE_SIZE = 150
MODEL_FILENAME = "classification_cnn.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BRISC 2025 CNN classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    return parser.parse_args()


def split_classification_rows(df: pd.DataFrame, split: str, limit: int | None) -> pd.DataFrame:
    rows = df[(df["task"] == "classification") & (~df["is_mask"]) & (df["split"] == split)].copy()
    rows = rows.sort_values(["tumor_label", "filename"]).reset_index(drop=True)
    if limit and limit < len(rows):
        rows = rows.groupby("tumor_label", group_keys=False).head(max(1, limit // rows["tumor_label"].nunique()))
    return rows.reset_index(drop=True)


def build_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.06),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )

    inputs = tf.keras.Input(shape=input_shape)
    x = data_augmentation(inputs)

    def conv_block(x, filters):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.25)(x)
        return x

    x = conv_block(x, 32)
    x = conv_block(x, 64)
    x = conv_block(x, 128)
    x = conv_block(x, 256)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    args = parse_args()
    reports_dir = ensure_reports_dir()
    df = load_manifest(args.data_dir)

    train_df = split_classification_rows(df, "train", args.max_train)
    test_df = split_classification_rows(df, "test", args.max_test)

    labels = sorted(train_df["tumor_label"].unique())
    label_to_index = {label: i for i, label in enumerate(labels)}

    print(f"Loading images: {len(train_df)} train, {len(test_df)} test")
    x_train = build_cnn_batch(train_df["path"], size=args.image_size)
    x_test = build_cnn_batch(test_df["path"], size=args.image_size)
    y_train = train_df["tumor_label"].map(label_to_index).to_numpy()
    y_test = test_df["tumor_label"].map(label_to_index).to_numpy()

    # Hold out a validation slice from the training split.
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x_train))
    val_count = max(1, int(0.15 * len(x_train)))
    val_idx, train_idx = idx[:val_count], idx[val_count:]
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    x_train, y_train = x_train[train_idx], y_train[train_idx]

    class_weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_train)
    class_weight = {i: w for i, w in enumerate(class_weights)}

    model = build_cnn((args.image_size, args.image_size, 1), num_classes=len(labels))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    probs = model.predict(x_test, batch_size=args.batch_size)
    predictions_idx = np.argmax(probs, axis=1)
    predictions = [labels[i] for i in predictions_idx]
    y_test_labels = [labels[i] for i in y_test]

    metrics = {
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "image_size": args.image_size,
        "accuracy": float(accuracy_score(y_test_labels, predictions)),
        "model": "CNN: 4 conv blocks (32/64/128/256) + GAP + dense head, trained from scratch",
        "classification_report": classification_report(y_test_labels, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test_labels, predictions, labels=labels).tolist(),
        "labels": labels,
    }

    write_json(reports_dir / "classification_metrics.json", metrics)
    model.save(reports_dir / MODEL_FILENAME)
    with open(reports_dir / "class_labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Wrote {reports_dir / 'classification_metrics.json'}")
    print(f"Wrote {reports_dir / MODEL_FILENAME}")


if __name__ == "__main__":
    main()
