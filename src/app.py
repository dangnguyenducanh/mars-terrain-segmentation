"""Gradio demo: upload a rover image, get terrain drawn on top with sand highlighted.

python src/app.py runs/<run>/model.pt
"""
import sys

import gradio as gr
import numpy as np
import torch

from evaluate import DEV, predict

COLORS = np.array([[150, 110, 60], [90, 90, 160], [255, 220, 0], [220, 40, 40]], dtype=np.float32)  # soil, bedrock, sand, big rock
model = torch.load(sys.argv[1], weights_only=False).to(DEV).eval()


def overlay(img):
    gray = np.array(img.convert("L"))
    cls = predict(model, gray)
    alpha = np.where(cls == 2, 0.6, 0.35)[..., None]  # sand stands out: it is what trapped Spirit
    out = np.repeat(gray[..., None], 3, -1) * (1 - alpha) + COLORS[cls] * alpha
    share = {n: float((cls == i).mean()) for i, n in enumerate(["soil", "bedrock", "sand", "big rock"])}
    return out.astype(np.uint8), share


gr.Interface(overlay, gr.Image(type="pil", label="Rover navcam image"),
             [gr.Image(label="Terrain (yellow = sand, red = big rock)"), gr.Label(label="Share of image")],
             title="Mars rover terrain segmentation (AI4MARS)").launch()
