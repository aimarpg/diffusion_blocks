"""Construccion del modelo a partir de configs/."""

from __future__ import annotations

import torch.nn as nn


def construir_modelo(cfg: dict) -> nn.Module:
    """Construye la arquitectura seleccionada en configs/."""
    nombre = cfg["modelo"]["nombre"]
    if nombre == "language":
        from src.models.language import LanguageModel
        return LanguageModel(cfg["modelo"])
    raise ValueError(f"modelo desconocido: {nombre}")
