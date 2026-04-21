# 🧠 BrainScan AI — Brain Tumor Detection System

Automated brain-tumor detection from MRI images using **ResNet50 transfer learning** and **GradCAM** localisation. Classifies four categories: **Glioma · Meningioma · Pituitary · No Tumor** and highlights the tumor location on the scan.

---

## Project Structure

```
brain-tumor-detection/
├── backend/
│   ├── app.py          ← Flask API server
│   ├── model.py        ← ResNet50 architecture + inference
│   ├── gradcam.py      ← GradCAM heatmap + location extraction
│   ├── train.py        ← Two-stage transfer-learning training script
│   ├── requirements.txt
│   └── models/         ← Put resnet50_brain_tumor.h5 here after training
├── frontend/
│   └── index.html      ← Single-page medical imaging UI
├── Dockerfile
├── render.yaml         ← Render.com deployment config
└── README.md
```

---

## Quick Start (local)

### 1. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2a. Run with Claude Vision API (no training needed)
Set your Anthropic API key and start the server:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
python app.py
```
Open http://localhost:5000

### 2b. Run with trained ResNet50 model (recommended)
First train the model (see Training section), then:
```bash
# weights will auto-load from models/resnet50_brain_tumor.h5
python app.py
```

---

## Training the Model

### Step 1 — Download the dataset
```bash
# Install Kaggle CLI
pip install kaggle

# Download dataset (requires Kaggle account + API token)
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
unzip brain-tumor-mri-dataset.zip -d data/
```

Dataset structure expected:
```
data/
  Training/
    glioma/        (1261 images)
    meningioma/    (1339 images)
    no_tumor/      (1595 images)
    pituitary/     (1457 images)
  Testing/
    glioma/        (300 images)
    meningioma/    (306 images)
    no_tumor/      (405 images)
    pituitary/     (300 images)
```

### Step 2 — Train
```bash
python train.py \
  --data_dir      ./data \
  --out_dir       ./models \
  --epochs_stage1 10 \
  --epochs_stage2 40
```

Training takes ~60 minutes on a free Google Colab GPU.
Best checkpoint saved to `models/resnet50_brain_tumor.h5`.

Expected results (matching the paper):
| Stage          | Val Accuracy |
|----------------|-------------|
| Feature extract| ~94.5%      |
| Fine-tuned     | ~97.8%      |

### Google Colab training
Upload the project to Colab, mount Google Drive, and run:
```python
!python train.py --data_dir /content/data --out_dir /content/drive/MyDrive/brain-tumor-models
```

---

## API Reference

### `GET /api/health`
```json
{ "status": "ok", "mode": "model" }
```

### `POST /api/analyze`
**Request:**
```json
{ "image": "data:image/jpeg;base64,/9j/..." }
```

**Response:**
```json
{
  "success": true,
  "tumor_type": "glioma",
  "confidence": 97.4,
  "all_probs": { "glioma": 97.4, "meningioma": 1.2, "no_tumor": 0.8, "pituitary": 0.6 },
  "heatmap": "data:image/jpeg;base64,...",
  "location": {
    "x": 0.38,
    "y": 0.32,
    "region": "frontal_lobe",
    "hemisphere": "left"
  },
  "location_description": "Tumor detected in the left frontal lobe",
  "mri_characteristics": "Irregular hypointense mass with perilesional edema",
  "clinical_note": "High-grade glioma suspected; urgent neurosurgical referral recommended",
  "mode": "model"
}
```

---

## Deploy to Render.com (free)

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your GitHub repo
4. Select **Docker** as environment (Render auto-detects `Dockerfile`)
5. Add environment variable: `ANTHROPIC_API_KEY = sk-ant-...`
6. Click **Deploy**

Your app will be live at `https://brainscan-ai.onrender.com`

> **Note:** The free tier sleeps after 15 min of inactivity. Upgrade to Starter ($7/mo) for always-on.

### Adding trained model weights to Render
Option A — Upload to Hugging Face Hub and download on startup:
```python
# In app.py, before loading model:
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="your-username/brain-tumor-weights",
                filename="resnet50_brain_tumor.h5",
                local_dir="models/")
```

Option B — Mount a Render Disk and upload the `.h5` file via SSH.

---

## Modes of Operation

| Mode | When active | Accuracy |
|------|-------------|----------|
| **ResNet50 + GradCAM** | `models/resnet50_brain_tumor.h5` exists | ~97.8% |
| **Claude Vision API** | No model file; `ANTHROPIC_API_KEY` set | High (vision LLM) |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11 · Flask · Gunicorn |
| ML Framework | TensorFlow 2.16 · Keras |
| Model | ResNet50 (ImageNet → fine-tuned) |
| Localisation | GradCAM (Gradient-weighted CAMs) |
| AI Fallback | Anthropic Claude Vision API |
| Frontend | Vanilla HTML/CSS/JS |
| Containerisation | Docker |
| Deployment | Render.com |

---

## References

Based on: *Brain Tumor Detection Using Deep Learning and Transfer Learning: A Comparative Study of ResNet and MobileNet Architectures on MRI Images* — Grisha Nagpal, E23CSEU0036

Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — Msoud Nickparvar

---

## Disclaimer

This system is intended for **research and educational purposes only**. It is not a certified medical device and must not be used for clinical diagnosis without supervision by qualified medical professionals.
