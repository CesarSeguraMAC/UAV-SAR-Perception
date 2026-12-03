
import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(BASE, "weights")

CLASES = {
    0: "De pie",
    1: "Sentada/agachada",
    2: "Acostada"
}

PESOS = {
    "resnet18": 1/3,
    "efficientnet_b0": 1/3,
    "vit_b16": 1/3
}

def transformacion():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def cargar_ensamble(device=None):
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 3)
    resnet.load_state_dict(torch.load(
        os.path.join(WEIGHTS, "resnet18.pth"),
        map_location=device,
        weights_only=True
    ))

    efficientnet = models.efficientnet_b0(weights=None)
    efficientnet.classifier[1] = nn.Linear(
        efficientnet.classifier[1].in_features, 3
    )
    efficientnet.load_state_dict(torch.load(
        os.path.join(WEIGHTS, "efficientnet_b0.pth"),
        map_location=device,
        weights_only=True
    ))

    vit = models.vit_b_16(weights=None)
    vit.heads.head = nn.Linear(vit.heads.head.in_features, 3)
    vit.load_state_dict(torch.load(
        os.path.join(WEIGHTS, "vit_b16.pth"),
        map_location=device,
        weights_only=True
    ))

    modelos = {
        "resnet18": resnet.to(device).eval(),
        "efficientnet_b0": efficientnet.to(device).eval(),
        "vit_b16": vit.to(device).eval()
    }

    detector = YOLO(os.path.join(WEIGHTS, "yolo11s_best.pt"))

    return modelos, detector, transformacion(), device

def predecir_ensamble(recorte_rgb, modelos, transform, device):
    """
    Recibe un recorte RGB como PIL.Image o array RGB.
    """

    if not isinstance(recorte_rgb, Image.Image):
        recorte_rgb = Image.fromarray(recorte_rgb)

    tensor = transform(recorte_rgb.convert("RGB"))
    tensor = tensor.unsqueeze(0).to(device)

    probabilidades = {}

    with torch.no_grad():
        for nombre, modelo in modelos.items():
            logits = modelo(tensor)
            probabilidades[nombre] = torch.softmax(logits, dim=1)

        promedio = sum(
            PESOS[nombre] * probabilidades[nombre]
            for nombre in probabilidades
        )

    confianza, clase = promedio.max(dim=1)
    clase = int(clase.item())

    individuales = {
        nombre: {
            "clase": int(probs.argmax(dim=1).item()),
            "postura": CLASES[int(probs.argmax(dim=1).item())]
        }
        for nombre, probs in probabilidades.items()
    }

    return {
        "clase": clase,
        "postura": CLASES[clase],
        "confianza": float(confianza.item()),
        "probabilidades": promedio[0].cpu().tolist(),
        "individuales": individuales
    }
