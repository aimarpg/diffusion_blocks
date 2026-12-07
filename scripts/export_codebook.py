#!/usr/bin/env python3
"""Extrae la matriz de embeddings de un modelo de Hugging Face como codebook externo.

    python scripts/export_codebook.py --config configs/d/codebook_smollm2.yaml

Guarda los pesos originales en float32, sin normalizar: la normalización es un
hiperparámetro de cada experimento (modelo.codebook en su config).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.codebook import file_sha256  # noqa: E402


def export(cfg: dict) -> Path:
    """Descarga el fichero de pesos fijado por revisión y escribe el codebook con metadatos."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    output = Path(cfg['output'])
    if output.is_absolute():
        raise ValueError('La salida debe ser una ruta relativa al proyecto')
    weights = hf_hub_download(cfg['model_id'], cfg['weights_file'], revision=cfg['revision'])
    with safe_open(weights, framework='pt') as handle:
        matrix = handle.get_tensor(cfg['tensor']).float().contiguous()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    torch.save({'weight': matrix, 'source': {'model_id': cfg['model_id'], 'revision': cfg['revision'],
                'weights_file': cfg['weights_file'], 'weights_sha256': file_sha256(Path(weights)), 'tensor': cfg['tensor']}},
               temporary)
    temporary.replace(output)
    print(f'codebook {tuple(matrix.shape)} -> {output}\nsha256: {file_sha256(output)}')
    return output


def main() -> int:
    """Lee la configuración y exporta el codebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/d/codebook_smollm2.yaml'))
    args = parser.parse_args()
    export(yaml.safe_load(args.config.read_text(encoding='utf-8')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
