"""
server.py — PneumoScan inference server
Run from the project root:

    python app/server.py

Then open app/index.html in your browser (or just double-click it).
The server will listen on http://localhost:5000
"""

import sys
import os
from pathlib import Path

# Make sure we can import from the project root
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io
import numpy as np

app = Flask(__name__)
CORS(app)  # Allow the HTML file to call this server from any origin

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

# Model definitions (must match the notebook exactly)

class MLP(nn.Module):
    def __init__(self, input_dim=4096, dropout_p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(512, 256),       nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(256, 1),         nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x.view(x.size(0), -1)).squeeze(1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
    def forward(self, x): return self.block(x)


class CNNFromScratch(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 512), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.classifier(self.features(x).view(x.size(0), -1)).squeeze(1)


class ResNetHead(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, 256), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.layers(x).squeeze(1)


# Load models at startup

MODELS = {}
MODELS_DIR = ROOT / 'models'

def load_models():
    # Logistic Regression (weights saved as numpy)
    lr_path = MODELS_DIR / 'logreg_weights.npy'
    if lr_path.exists():
        data = np.load(str(lr_path), allow_pickle=True).item()
        MODELS['logreg'] = {'W': data['W'], 'b': data['b'], 'type': 'logreg'}
        print('  ✓ Logistic Regression loaded')
    else:
        print('  ✗ logreg_weights.npy not found')

    #  MLP
    mlp_path = MODELS_DIR / 'mlp_best.pt'
    if mlp_path.exists():
        m = MLP().to(DEVICE)
        m.load_state_dict(torch.load(str(mlp_path), map_location=DEVICE))
        m.eval()
        MODELS['mlp'] = {'model': m, 'type': 'mlp'}
        print('  ✓ MLP loaded')
    else:
        print('  ✗ mlp_best.pt not found')

    # CNN
    cnn_path = MODELS_DIR / 'cnn_best.pt'
    if cnn_path.exists():
        m = CNNFromScratch().to(DEVICE)
        m.load_state_dict(torch.load(str(cnn_path), map_location=DEVICE))
        m.eval()
        MODELS['cnn'] = {'model': m, 'type': 'cnn'}
        print('  ✓ CNN from Scratch loaded')
    else:
        print('  ✗ cnn_best.pt not found')

    # ResNet-18
    rn_path = MODELS_DIR / 'resnet18.pt'
    if rn_path.exists():
        rn = models.resnet18(weights=None)
        rn.fc = ResNetHead(rn.fc.in_features)
        rn.load_state_dict(torch.load(str(rn_path), map_location=DEVICE))
        rn = rn.to(DEVICE)
        rn.eval()
        MODELS['resnet'] = {'model': rn, 'type': 'resnet'}
        print('  ✓ ResNet-18 loaded')
    else:
        print('  ✗ resnet18.pt not found')

    print(f'\n  {len(MODELS)} model(s) ready. Server starting...\n')


# Transforms

transform_64 = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

transform_224 = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# Inference endpoint

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    model_key = request.form.get('model', 'resnet')

    if model_key not in MODELS:
        return jsonify({'error': f'Model "{model_key}" not loaded'}), 400

    try:
        img_bytes = request.files['image'].read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        m_info = MODELS[model_key]

        if m_info['type'] == 'logreg':
            # NumPy inference
            img_np = np.array(
                Image.open(io.BytesIO(img_bytes)).convert('L').resize((64, 64))
            ).flatten() / 255.0
            img_np = (img_np - 0.5) / 0.5  # same normalization as training
            z = img_np @ m_info['W'] + m_info['b']
            prob = float(1 / (1 + np.exp(-np.clip(z, -500, 500))))

        elif m_info['type'] in ('mlp', 'cnn'):
            tensor = transform_64(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                prob = float(m_info['model'](tensor).cpu().item())

        elif m_info['type'] == 'resnet':
            tensor = transform_224(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                prob = float(m_info['model'](tensor).cpu().item())

        label = 'PNEUMONIA' if prob >= 0.5 else 'NORMAL'
        return jsonify({
            'probability': round(prob, 4),
            'label': label,
            'model': model_key,
            'real_inference': True
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': list(MODELS.keys()),
        'device': str(DEVICE)
    })


if __name__ == '__main__':
    print('\n' + '='*50)
    print('  PneumoScan — Inference Server')
    print('='*50)
    print('\nLoading models...')
    load_models()
    app.run(host='0.0.0.0', port=5000, debug=False)
