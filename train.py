"""
Train lại model nhận diện bệnh khoai tây với kỹ thuật tốt hơn.

Cải tiến so với model cũ:
- Transfer Learning với EfficientNetB0 (pretrained ImageNet)
- Data Augmentation mạnh hơn
- Learning Rate Scheduler
- Early Stopping + Model Checkpoint
- Class weights để xử lý imbalanced data
- Fine-tuning sau khi train base

Cách dùng:
    python train.py --data ./dataset --epochs 30 --batch 32
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
import matplotlib.pyplot as plt
from pathlib import Path

# ── Cấu hình ─────────────────────────────────────────────────────────────────
IMAGE_SIZE   = (256, 256)
BATCH_SIZE   = 32
EPOCHS_HEAD  = 15    # train phần head trước (base frozen)
EPOCHS_FINE  = 20    # fine-tune toàn bộ
LR_HEAD      = 1e-3
LR_FINE      = 1e-5
CLASS_NAMES  = ["Early Blight", "Late Blight", "Healthy"]

# ── Data Augmentation ─────────────────────────────────────────────────────────
def build_augmentation():
    """Augmentation mạnh để tăng tính đa dạng data."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.15),
        layers.RandomBrightness(0.2),
        layers.RandomContrast(0.2),
        layers.RandomTranslation(0.1, 0.1),
    ], name="augmentation")

# ── Load Dataset ──────────────────────────────────────────────────────────────
def load_datasets(data_dir: str):
    """
    Load dataset từ thư mục có cấu trúc:
    data_dir/
        Early Blight/  (hoặc Potato___Early_blight)
        Late Blight/   (hoặc Potato___Late_blight)
        Healthy/       (hoặc Potato___healthy)
    """
    data_path = Path(data_dir)
    print(f"\n📂 Đọc dataset từ: {data_path.resolve()}")

    # Tự động detect tên thư mục (PlantVillage dùng tên dài)
    subdirs = [d.name for d in data_path.iterdir() if d.is_dir()]
    print(f"   Thư mục con: {subdirs}")

    train_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    val_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"   Classes ({num_classes}): {class_names}")

    # Đếm số lượng mỗi class để tính class weights
    class_counts = {}
    for images, labels in train_ds.unbatch():
        label_idx = tf.argmax(labels).numpy()
        class_counts[label_idx] = class_counts.get(label_idx, 0) + 1

    total = sum(class_counts.values())
    class_weights = {
        i: total / (num_classes * count)
        for i, count in class_counts.items()
    }
    print(f"   Class weights: {class_weights}")

    # Optimize pipeline
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds   = val_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names, class_weights

# ── Build Model ───────────────────────────────────────────────────────────────
def build_model(num_classes: int):
    """
    Transfer Learning với EfficientNetB0:
    - Pretrained trên ImageNet (1.2M ảnh)
    - Thêm head tùy chỉnh cho bài toán khoai tây
    """
    augmentation = build_augmentation()

    # Base model - freeze weights
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    base.trainable = False  # freeze khi train head

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))

    # Augmentation chỉ áp dụng lúc training
    x = augmentation(inputs)

    # EfficientNet đã có preprocessing riêng
    x = base(x, training=False)

    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    return model, base

# ── Train ─────────────────────────────────────────────────────────────────────
def train(data_dir: str, output_path: str = "potato_disease_model_v2.keras"):

    # Load data
    train_ds, val_ds, class_names, class_weights = load_datasets(data_dir)
    num_classes = len(class_names)

    # Build model
    print("\n🏗  Xây dựng model EfficientNetB0...")
    model, base = build_model(num_classes)

    # Callbacks
    os.makedirs("logs", exist_ok=True)
    callbacks_head = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        ModelCheckpoint("best_head.keras", save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        TensorBoard(log_dir="logs/head"),
    ]

    # ── Phase 1: Train HEAD (base frozen) ────────────────────────────────────
    print(f"\n🔵 Phase 1: Train HEAD ({EPOCHS_HEAD} epochs, base frozen)")
    model.compile(
        optimizer=keras.optimizers.Adam(LR_HEAD),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        callbacks=callbacks_head,
        class_weight=class_weights,
    )

    # ── Phase 2: Fine-tune (unfreeze top layers) ─────────────────────────────
    print(f"\n🟡 Phase 2: Fine-tuning ({EPOCHS_FINE} epochs, top layers unfrozen)")

    # Unfreeze top 30 layers của EfficientNet
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(LR_FINE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_fine = [
        EarlyStopping(patience=7, restore_best_weights=True, monitor="val_accuracy"),
        ModelCheckpoint(output_path, save_best_only=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.3, patience=4, min_lr=1e-7, verbose=1),
        TensorBoard(log_dir="logs/finetune"),
    ]

    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE,
        callbacks=callbacks_fine,
        class_weight=class_weights,
    )

    # ── Đánh giá ─────────────────────────────────────────────────────────────
    print("\n📊 Đánh giá trên validation set:")
    loss, acc = model.evaluate(val_ds)
    print(f"   Loss: {loss:.4f} | Accuracy: {acc*100:.2f}%")

    # ── Vẽ biểu đồ ───────────────────────────────────────────────────────────
    plot_history(history_head, history_fine)

    print(f"\n✅ Model đã lưu tại: {output_path}")
    print(f"   → Copy file này vào thư mục backend/ để dùng")
    print(f"   → Class names theo thứ tự: {class_names}")
    print(f"   ⚠️  Nếu thứ tự class khác Early/Late/Healthy,")
    print(f"      hãy cập nhật CLASS_NAMES trong backend/main.py")

    return model, class_names


def plot_history(history_head, history_fine):
    """Vẽ biểu đồ accuracy & loss."""
    acc  = history_head.history["accuracy"]  + history_fine.history["accuracy"]
    val  = history_head.history["val_accuracy"] + history_fine.history["val_accuracy"]
    loss = history_head.history["loss"] + history_fine.history["loss"]
    vloss= history_head.history["val_loss"] + history_fine.history["val_loss"]
    ep   = range(1, len(acc) + 1)
    fine_start = len(history_head.history["accuracy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(ep, acc,  label="Train Accuracy")
    ax1.plot(ep, val,  label="Val Accuracy")
    ax1.axvline(fine_start, color="orange", linestyle="--", label="Fine-tune start")
    ax1.set_title("Accuracy"); ax1.legend(); ax1.set_xlabel("Epoch")

    ax2.plot(ep, loss,  label="Train Loss")
    ax2.plot(ep, vloss, label="Val Loss")
    ax2.axvline(fine_start, color="orange", linestyle="--", label="Fine-tune start")
    ax2.set_title("Loss"); ax2.legend(); ax2.set_xlabel("Epoch")

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=120)
    print("📈 Biểu đồ lưu tại: training_history.png")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Potato Disease Model v2")
    parser.add_argument("--data",   default="./dataset", help="Đường dẫn đến dataset")
    parser.add_argument("--output", default="potato_disease_model_v2.keras", help="Tên file model output")
    parser.add_argument("--epochs-head", type=int, default=EPOCHS_HEAD)
    parser.add_argument("--epochs-fine", type=int, default=EPOCHS_FINE)
    parser.add_argument("--batch",  type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    EPOCHS_HEAD = args.epochs_head
    EPOCHS_FINE = args.epochs_fine
    BATCH_SIZE  = args.batch

    train(args.data, args.output)
