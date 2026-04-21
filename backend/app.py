import os, base64, io, json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

MODEL_PATH = 'models/resnet50_brain_tumor.h5'
USE_MODEL   = os.path.exists(MODEL_PATH)

if USE_MODEL:
    from model import predict_image
    from gradcam import get_gradcam
    print("[INFO] Trained model found — using ResNet50 + GradCAM")
else:
    print("[INFO] No trained weights found — using Claude Vision API fallback")
    print("[INFO] Train with: python train.py  (requires Kaggle dataset)")


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'mode': 'model' if USE_MODEL else 'ai_vision'})

@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        data     = request.get_json(force=True)
        img_b64  = data.get('image', '')

        # Decode image
        raw = img_b64.split(',')[1] if ',' in img_b64 else img_b64
        pil_img = Image.open(io.BytesIO(base64.b64decode(raw))).convert('RGB')

        if USE_MODEL:
            result = _run_model(pil_img)
        else:
            result = _run_claude(img_b64)

        return jsonify({'success': True, **result})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ── Inference helpers ───────────────────────────────────────────────────────

def _run_model(pil_img):
    pred               = predict_image(pil_img)
    heatmap_b64, loc   = get_gradcam(pil_img, pred['class_idx'])
    return {**pred, 'heatmap': heatmap_b64, 'location': loc, 'mode': 'model'}


def _run_claude(img_b64):
    import anthropic

    api_key = os.environ.get('ANTHROPIC_API_KEY', '')
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY env var not set and no trained model found.")

    client = anthropic.Anthropic(api_key=api_key)
    raw    = img_b64.split(',')[1] if ',' in img_b64 else img_b64

    prompt = """You are a brain tumor detection AI trained on 7 023 MRI scans (ResNet50 + MobileNetV2).
Analyze this MRI and respond ONLY with valid JSON — no markdown, no backticks:
{
  "tumor_type":          "glioma"|"meningioma"|"pituitary"|"no_tumor",
  "confidence":          <integer 60-99>,
  "all_probs":           {"glioma":<float>,"meningioma":<float>,"pituitary":<float>,"no_tumor":<float>},
  "location": {
    "x":         <float 0.05-0.95, normalized horizontal position>,
    "y":         <float 0.05-0.95, normalized vertical position>,
    "region":    "frontal_lobe"|"parietal_lobe"|"temporal_lobe"|"occipital_lobe"|"cerebellum"|"brainstem"|"pituitary_region"|"none",
    "hemisphere":"left"|"right"|"bilateral"|"central"|"not_applicable"
  },
  "location_description": "<natural language location>",
  "mri_characteristics":  "<visible MRI features in 1-2 sentences>",
  "clinical_note":        "<one sentence clinical implication>"
}"""

    resp = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=600,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image",
                 "source": {"type": "base64", "media_type": "image/jpeg", "data": raw}},
                {"type": "text", "text": prompt}
            ]
        }]
    )

    result          = json.loads(resp.content[0].text)
    result['heatmap'] = None
    result['mode']  = 'ai_vision'
    return result


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
