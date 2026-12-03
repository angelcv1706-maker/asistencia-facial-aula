"""Arquitecturas de la red profunda (PyTorch / torchvision).

ResNet18 preentrenada en ImageNet (He et al., 2016): con ~200 imágenes por estudiante no es
viable entrenar 11 M de parámetros desde cero; se congelan conv1 + layer1..layer3 (filtros
genéricos de bordes y texturas) y se reentrena layer4 + una cabeza nueva.
MobileNetV2 (Sandler et al., 2018) queda como alternativa ligera para la latencia en CPU.

[3x112x112] → ResNet18 (conv1..layer3 congelados, layer4 entrenable) → GAP (512)
            → Linear(512→256) → ReLU → Dropout(0.3) → Linear(256→K)   K = estudiantes + DESCONOCIDO
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def _cabeza(entrada: int, n_clases: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(entrada, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
                         nn.Linear(256, n_clases))


def construir_modelo(arquitectura: str, n_clases: int, preentrenado: bool = True) -> nn.Module:
    if arquitectura == "resnet18":
        pesos = models.ResNet18_Weights.IMAGENET1K_V1 if preentrenado else None
        m = models.resnet18(weights=pesos)
        congelados = [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3]
        m.fc = _cabeza(512, n_clases)
    elif arquitectura == "mobilenet_v2":
        pesos = models.MobileNet_V2_Weights.IMAGENET1K_V1 if preentrenado else None
        m = models.mobilenet_v2(weights=pesos)
        congelados = [m.features[:14]]
        m.classifier = _cabeza(1280, n_clases)
    else:
        raise ValueError(arquitectura)
    if preentrenado:
        for mod in congelados:
            for p in mod.parameters():
                p.requires_grad = False
    m._congelados = congelados if preentrenado else []
    return m


def modo_entrenamiento(m: nn.Module) -> None:
    """train() en la red, pero las capas congeladas en eval(): si no, BatchNorm sigue
    actualizando sus estadísticas aunque sus pesos estén congelados."""
    m.train()
    for mod in getattr(m, "_congelados", []):
        mod.eval()
