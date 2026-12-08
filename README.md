<h1 align="center">🧠 Image Classifier — Transfer Learning</h1>
<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/torchvision-ResNet%20%7C%20EfficientNet-orange?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Gradio-demo-F97316?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">Bring any folder of labeled images → get a trained classifier and a web demo.</p>

## ✨ Features
- 🔁 Transfer learning from ImageNet (ResNet-18 / EfficientNet-B0)
- 🎨 Augmentation, AdamW, cosine LR, label smoothing
- 💾 Best checkpoint + `metrics.json` saved automatically
- 🌐 One-command Gradio web demo

## 📁 Dataset layout
```
data/
├── train/  cats/ dogs/ ...
└── val/    cats/ dogs/ ...
```
Works with any Kaggle classification dataset in this format.

## 🚀 Usage
```bash
pip install -r requirements.txt
python train.py --data data --arch efficientnet_b0 --epochs 15
python app.py      # opens web demo
```

## 📄 License
MIT © Sherzodjon Jorayev
