"""
train.py — Two-stage transfer learning for brain-tumor MRI classification.

Dataset : Kaggle "Brain Tumor MRI Dataset" by Msoud Nickparvar
          kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset

Usage   : python train.py --data_dir ./data --epochs_stage1 10 --epochs_stage2 40
"""
import argparse, os, json
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks
from pathlib import Path

CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']
IMG_SIZE    = 224
BATCH_SIZE  = 32
AUTOTUNE    = tf.data.AUTOTUNE


# ── Data pipeline ────────────────────────────────────────────────────────────

def make_dataset(split_dir: str, augment: bool, batch_size: int):
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        class_names   = CLASS_NAMES,
        image_size    = (IMG_SIZE, IMG_SIZE),
        batch_size    = batch_size,
        shuffle       = augment,
        seed          = 42,
    )

    # ImageNet normalisation
    norm = tf.keras.layers.Rescaling(1./255)

    if augment:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal'),
            tf.keras.layers.RandomRotation(0.055),           # ±20°
            tf.keras.layers.RandomZoom((-0.2, 0.2)),
            tf.keras.layers.RandomContrast(0.2),
        ])
        ds = ds.map(lambda x, y: (aug(norm(x), training=True), y),
                    num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(lambda x, y: (norm(x), y),
                    num_parallel_calls=AUTOTUNE)

    # Subtract ImageNet mean / std after [0,1] rescaling
    mean = tf.constant([0.485, 0.456, 0.406])
    std  = tf.constant([0.229, 0.224, 0.225])
    ds   = ds.map(lambda x, y: ((x - mean) / std, y),
                  num_parallel_calls=AUTOTUNE)

    return ds.prefetch(AUTOTUNE)


# ── Model ────────────────────────────────────────────────────────────────────

def build_model(n_classes: int = 4) -> tf.keras.Model:
    base = tf.keras.applications.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base.trainable = False   # frozen for Stage 1

    x   = base.output
    x   = tf.keras.layers.GlobalAveragePooling2D()(x)
    x   = tf.keras.layers.Dense(512, activation='relu')(x)
    x   = tf.keras.layers.BatchNormalization()(x)
    x   = tf.keras.layers.Dropout(0.5)(x)
    x   = tf.keras.layers.Dense(256, activation='relu')(x)
    x   = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(n_classes, activation='softmax')(x)

    return tf.keras.Model(inputs=base.input, outputs=out,
                          name='BrainTumorResNet50')


# ── Training ─────────────────────────────────────────────────────────────────

def train(data_dir: str, epochs_s1: int, epochs_s2: int,
          unfreeze_layers: int, out_dir: str):

    train_dir = os.path.join(data_dir, 'Training')
    test_dir  = os.path.join(data_dir, 'Testing')

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Training directory not found: {train_dir}\n"
            "Download from Kaggle: kaggle datasets download -d "
            "masoudnickparvar/brain-tumor-mri-dataset"
        )

    print(f"\n[train] Loading data from {data_dir}")
    train_ds = make_dataset(train_dir, augment=True,  batch_size=BATCH_SIZE)
    val_ds   = make_dataset(test_dir,  augment=False, batch_size=BATCH_SIZE)

    model = build_model()
    os.makedirs(out_dir, exist_ok=True)

    cb = [
        callbacks.ModelCheckpoint(
            filepath   = os.path.join(out_dir, 'resnet50_brain_tumor.h5'),
            monitor    = 'val_accuracy',
            save_best_only = True,
            save_weights_only = True,
            verbose    = 1
        ),
        callbacks.EarlyStopping(
            monitor  = 'val_loss',
            patience = 10,
            restore_best_weights = True,
            verbose  = 1
        ),
        callbacks.ReduceLROnPlateau(
            monitor  = 'val_loss',
            factor   = 0.5,
            patience = 5,
            min_lr   = 1e-7,
            verbose  = 1
        ),
    ]

    # ── Stage 1: train head only ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Stage 1 — Feature extraction  ({epochs_s1} epochs, LR=1e-3)")
    print('='*60)
    model.compile(
        optimizer = tf.keras.optimizers.Adam(1e-3),
        loss      = 'sparse_categorical_crossentropy',
        metrics   = ['accuracy']
    )
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_s1,
                   callbacks=cb, verbose=1)

    # ── Stage 2: fine-tune upper backbone ──────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Stage 2 — Fine-tuning last {unfreeze_layers} layers  "
          f"({epochs_s2} epochs, LR=1e-5)")
    print('='*60)

    base = model.get_layer('resnet50')
    base.trainable = True
    for layer in base.layers[:-unfreeze_layers]:
        layer.trainable = False

    model.compile(
        optimizer = tf.keras.optimizers.Adam(1e-5),
        loss      = 'sparse_categorical_crossentropy',
        metrics   = ['accuracy']
    )
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_s2,
                   callbacks=cb, verbose=1)

    # ── Evaluation ──────────────────────────────────────────────────────────
    print("\n[train] Evaluating on test set …")
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"[train] Test accuracy: {acc*100:.2f}%   loss: {loss:.4f}")

    # Save history
    history = {
        'stage1': h1.history,
        'stage2': h2.history,
        'final_accuracy': round(acc * 100, 2),
    }
    with open(os.path.join(out_dir, 'training_history.json'), 'w') as f:
        json.dump({k: {kk: [float(v) for v in vv] for kk, vv in v.items()}
                   if isinstance(v, dict) else v
                   for k, v in history.items()}, f, indent=2)

    print(f"\n[train] Weights saved to {out_dir}/resnet50_brain_tumor.h5")
    return acc


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Train ResNet50 brain tumor classifier')
    ap.add_argument('--data_dir',       default='./data',   help='Path to dataset root')
    ap.add_argument('--out_dir',        default='./models', help='Where to save weights')
    ap.add_argument('--epochs_stage1',  type=int, default=10)
    ap.add_argument('--epochs_stage2',  type=int, default=40)
    ap.add_argument('--unfreeze_layers',type=int, default=30,
                    help='Number of ResNet50 tail layers to unfreeze in Stage 2')
    args = ap.parse_args()

    train(
        data_dir       = args.data_dir,
        epochs_s1      = args.epochs_stage1,
        epochs_s2      = args.epochs_stage2,
        unfreeze_layers= args.unfreeze_layers,
        out_dir        = args.out_dir,
    )
