"""
ResNet50 model for brain-tumor classification.
4 classes: glioma | meningioma | no_tumor | pituitary
"""
import os
import numpy as np
import tensorflow as tf
from PIL import Image

CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']
IMG_SIZE    = 224
# ImageNet normalisation stats
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_model = None   # lazy-loaded singleton


# ── Architecture ────────────────────────────────────────────────────────────

def build_resnet50() -> tf.keras.Model:
    base = tf.keras.applications.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(4, activation='softmax')(x)
    return tf.keras.Model(inputs=base.input, outputs=out, name='BrainTumorResNet50')


def get_model() -> tf.keras.Model:
    global _model
    if _model is None:
        _model = build_resnet50()
        weights_path = 'models/resnet50_brain_tumor.h5'
        if os.path.exists(weights_path):
            _model.load_weights(weights_path)
            print(f"[model] Loaded trained weights from {weights_path}")
        else:
            print("[model] WARNING: No trained weights — using random/ImageNet init")
    return _model


# ── Pre-processing ───────────────────────────────────────────────────────────

def preprocess(pil_img: Image.Image) -> np.ndarray:
    img  = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr  = np.array(img, dtype=np.float32) / 255.0
    arr  = (arr - _MEAN) / _STD
    return np.expand_dims(arr, axis=0)


# ── Inference ────────────────────────────────────────────────────────────────

def predict_image(pil_img: Image.Image) -> dict:
    model = get_model()
    x     = preprocess(pil_img)
    preds = model.predict(x, verbose=0)[0]
    idx   = int(np.argmax(preds))

    # Ensure probabilities sum to ~100
    all_probs = {n: round(float(p) * 100, 1) for n, p in zip(CLASS_NAMES, preds)}

    return {
        'tumor_type':           CLASS_NAMES[idx],
        'confidence':           round(float(preds[idx]) * 100, 1),
        'class_idx':            idx,
        'all_probs':            all_probs,
        'location_description': '',
        'mri_characteristics':  '',
        'clinical_note':        '',
    }
