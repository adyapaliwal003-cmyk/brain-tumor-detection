"""
Gradient-weighted Class Activation Maps (GradCAM) for tumor localisation.
Returns a JPEG heatmap overlay (base64) + normalised (x, y) tumor centre.
"""
import base64
from io import BytesIO

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from model import get_model, preprocess, IMG_SIZE


# ── Region mapping ───────────────────────────────────────────────────────────

def _get_brain_region(nx: float, ny: float) -> str:
    """Map normalised (x,y) peak to an anatomical region label."""
    # Pituitary: centre, mid-low
    if 0.38 < nx < 0.62 and 0.52 < ny < 0.72:
        return 'pituitary_region'
    # Cerebellum: bottom strip
    if ny > 0.78:
        return 'cerebellum'
    # Brainstem: narrow centre column, mid-low
    if 0.42 < nx < 0.58 and 0.55 < ny < 0.80:
        return 'brainstem'
    # Temporal lobes: left/right flanks
    if (nx < 0.25 or nx > 0.75) and 0.38 < ny < 0.72:
        return 'temporal_lobe'
    # Top-front half → frontal; top-back → parietal; back → occipital
    if ny < 0.45:
        return 'frontal_lobe' if nx > 0.3 else 'parietal_lobe'
    if ny < 0.65:
        return 'parietal_lobe'
    return 'occipital_lobe'


# ── GradCAM core ─────────────────────────────────────────────────────────────

def get_gradcam(pil_img: Image.Image, class_idx: int):
    """
    Returns
    -------
    heatmap_b64 : str   — data-URI JPEG of heatmap overlaid on MRI
    location    : dict  — {x, y, region, hemisphere}
    """
    model = get_model()

    # Find last residual conv layer (works for ResNet50 fine-tuned variants)
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D,)):
            last_conv = layer
            break
    # Prefer the named layer if it exists
    try:
        last_conv = model.get_layer('conv5_block3_out')
    except ValueError:
        pass

    if last_conv is None:
        raise RuntimeError("Could not find a Conv2D layer for GradCAM.")

    grad_model = tf.keras.Model(
        inputs  = model.inputs,
        outputs = [last_conv.output, model.output]
    )

    img_arr = preprocess(pil_img)

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_arr)
        loss = preds[:, class_idx]

    grads    = tape.gradient(loss, conv_out)[0].numpy()   # (H, W, C)
    conv_out = conv_out[0].numpy()                         # (H, W, C)

    # Weighted sum → CAM
    weights = np.mean(grads, axis=(0, 1))                  # (C,)
    cam = np.zeros(conv_out.shape[:2], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_out[:, :, i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    vmin, vmax = cam.min(), cam.max()
    cam = (cam - vmin) / (vmax - vmin + 1e-8)

    # ── Tumor location ──────────────────────────────────────────────────────
    y_px, x_px = np.unravel_index(np.argmax(cam), cam.shape)
    nx = float(x_px) / IMG_SIZE
    ny = float(y_px) / IMG_SIZE

    hemisphere = (
        'left'    if nx < 0.46 else
        'right'   if nx > 0.54 else
        'central'
    )
    region = _get_brain_region(nx, ny)

    # ── Overlay ─────────────────────────────────────────────────────────────
    orig_arr = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)))

    # Jet heatmap → RGB
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend: 55 % original + 45 % heatmap
    overlay = cv2.addWeighted(orig_arr, 0.55, heatmap_rgb, 0.45, 0)

    # Draw cross-hair circle at peak
    cx, cy = int(nx * IMG_SIZE), int(ny * IMG_SIZE)
    cv2.circle(overlay, (cx, cy), 10, (255, 255, 0), 2)
    cv2.line(overlay, (cx - 14, cy), (cx + 14, cy), (255, 255, 0), 1)
    cv2.line(overlay, (cx, cy - 14), (cx, cy + 14), (255, 255, 0), 1)

    buf = BytesIO()
    Image.fromarray(overlay).save(buf, format='JPEG', quality=92)
    b64 = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

    return b64, {
        'x':          round(nx, 3),
        'y':          round(ny, 3),
        'region':     region,
        'hemisphere': hemisphere,
    }
