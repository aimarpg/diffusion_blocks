"""Carga de un codebook externo (embeddings preentrenados) en el modelo de lenguaje.

El codebook se sustituye tras construir el modelo, así que las demás inicializaciones
consumen el mismo RNG que con el codebook aleatorio. Queda en el state_dict: el
aplicativo no necesita el fichero original.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import Tensor

from src.models.language import LanguageModel

NORMALIZATIONS = ('none', 'global', 'rows')


def file_sha256(path: Path) -> str:
    """Hash SHA-256 de un fichero leído por bloques."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_codebook(weight: Tensor, settings: dict, sigma_data: float) -> Tensor:
    """Centra y reescala el codebook para que su escala case con sigma_data.

    'rows' fija cada fila a norma sqrt(d)·sigma_data (como el init aleatorio en promedio);
    'global' escala la matriz entera a RMS sigma_data por elemento conservando normas relativas.
    """
    method = settings.get('normalize', 'none')
    if method not in NORMALIZATIONS:
        raise ValueError(f'codebook.normalize debe ser uno de {NORMALIZATIONS}')
    weight = weight.float()
    if settings.get('center', False):
        # Estadística del propio codebook, no de datos: no hay fuga posible.
        weight = weight - weight.mean(0, keepdim=True)
    if method == 'rows':
        weight = weight / weight.norm(dim=1, keepdim=True).clamp_min(1e-12) * (weight.size(1) ** 0.5 * sigma_data)
    elif method == 'global':
        weight = weight * (sigma_data / weight.square().mean().sqrt())
    return weight


def apply_codebook(model: LanguageModel, cfg: dict, metadata: dict | None = None) -> dict | None:
    """Sustituye el embedding por el codebook de cfg['modelo']['codebook']; None si no hay.

    Verifica forma, hash opcional y que el tokenizer del codebook sea el de los datos.
    """
    settings = cfg['modelo'].get('codebook')
    if not settings:
        return None
    path = Path(settings['path'])
    if path.is_absolute():
        raise ValueError('codebook.path debe ser relativa al proyecto')
    if not path.exists():
        raise FileNotFoundError(f'Falta {path}: ejecutar scripts/export_codebook.py')
    digest = file_sha256(path)
    if settings.get('sha256') and settings['sha256'] != digest:
        raise ValueError(f'Hash de {path} distinto del declarado en la configuración')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    source = saved['source']
    # Exportados de HF: el tokenizer es el del propio repo; entrenados: se guarda explícito.
    tokenizer = (source.get('tokenizer_id', source.get('model_id')), source.get('tokenizer_revision', source.get('revision')))
    if metadata and metadata.get('tokenizer_id') and (metadata['tokenizer_id'], metadata.get('tokenizer_revision')) != tokenizer:
        raise ValueError('El codebook procede de un tokenizer/revisión distinto del de los datos')
    weight = saved['weight']
    expected = tuple(model.embedding.weight.shape)
    if tuple(weight.shape) != expected:
        raise ValueError(f'Codebook {tuple(weight.shape)} incompatible con embedding {expected}')
    weight = prepare_codebook(weight, settings, cfg['modelo']['noise']['sigma_data'])
    with torch.no_grad():
        model.embedding.weight.copy_(weight.to(model.embedding.weight.device))
    norms = weight.norm(dim=1)
    return {'path': str(path), 'sha256': digest, 'source': source, 'normalize': settings.get('normalize', 'none'),
            'center': bool(settings.get('center', False)), 'row_norm_mean': float(norms.mean()), 'row_norm_std': float(norms.std())}
