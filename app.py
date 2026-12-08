"""Gradio demo for a model trained with train.py."""
import gradio as gr
import torch
from torchvision import transforms

from train import MEAN, STD, build_model

ckpt = torch.load("model.pth", map_location="cpu")
model = build_model(ckpt["arch"], len(ckpt["classes"]))
model.load_state_dict(ckpt["state"])
model.eval()
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def predict(img):
    with torch.no_grad():
        p = torch.softmax(model(tf(img).unsqueeze(0))[0], 0)
    return {c: float(p[i]) for i, c in enumerate(ckpt["classes"])}


gr.Interface(predict, gr.Image(type="pil"), gr.Label(num_top_classes=5),
             title="🧠 Custom Image Classifier").launch()
