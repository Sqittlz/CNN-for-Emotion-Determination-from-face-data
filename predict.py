"""Usage: python predict.py photo.jpg"""
import sys
import cv2
import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import models
from train_emotion import eval_tf

if len(sys.argv) < 2:
    sys.exit("usage: python predict.py photo.jpg")

ckpt = torch.load("emotion_cnn.pt", map_location="cpu")
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, len(ckpt["classes"]))
model.load_state_dict(ckpt["model"])
model.eval()

img = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("L")   # fixes rotated phone photos

# the model was trained on tight face crops, so find the face first
import numpy as np
finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = finder.detectMultiScale(np.array(img), scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
if len(faces):
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])                # largest face
    img = img.crop((int(x), int(y), int(x + w), int(y + h)))
else:
    print("No face found; using the whole image (less reliable).")

with torch.no_grad():
    probs = model(eval_tf(img).unsqueeze(0)).softmax(1)[0]
for p, name in sorted(zip(probs.tolist(), ckpt["classes"]), reverse=True):
    print(f"{name:10} {p:.0%}")
