#!/usr/bin/env python3
"""Etapa 1 del codebook propio: entrena un AR pequeño con embedding libre y lo exporta.

    python scripts/train_codebook.py --config configs/d/codebook_small_ar.yaml
    python scripts/train_codebook.py --config configs/d/codebook_small_ar.yaml --export-only

El fichero resultante tiene el formato de scripts/export_codebook.py y se usa en
modelo.codebook de cualquier experimento, donde queda congelado.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.codebook import file_sha256  # noqa: E402


def export_trained(train_cfg: dict, train_config: str, output: Path) -> Path:
    """Escribe el embedding del checkpoint de la etapa 1 con metadatos de origen."""
    if output.is_absolute():
        raise ValueError('La salida debe ser una ruta relativa al proyecto')
    checkpoint = Path(train_cfg['salida']['directory']) / 'checkpoint.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['config']['modelo']['method'] != 'baseline' or saved['config']['modelo']['freeze_codebook']:
        raise ValueError('La etapa 1 debe ser un baseline con codebook entrenable')
    metadata = saved['metadata']
    source = {'kind': 'trained', 'train_config': train_config, 'checkpoint_sha256': file_sha256(checkpoint),
              'num_hidden_layers': saved['config']['modelo']['num_hidden_layers'], 'updates': saved['updates'],
              'tokenizer_id': metadata.get('tokenizer_id'), 'tokenizer_revision': metadata.get('tokenizer_revision')}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    torch.save({'weight': saved['model']['embedding.weight'].float().contiguous(), 'source': source}, temporary)
    temporary.replace(output)
    print(f'codebook -> {output}\nsha256: {file_sha256(output)}', flush=True)
    return output


def main() -> int:
    """Entrena la etapa 1 (salvo --export-only) y exporta el codebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/d/codebook_small_ar.yaml'))
    parser.add_argument('--export-only', action='store_true', help='Reutiliza el checkpoint de la etapa 1')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    train_cfg = yaml.safe_load(Path(cfg['train_config']).read_text(encoding='utf-8'))
    if not args.export_only:
        from src.training.probes import run_probe
        if not run_probe(train_cfg)['passed']:
            raise RuntimeError('La etapa 1 no cumple su criterio de aceptación')
    export_trained(train_cfg, cfg['train_config'], Path(cfg['output']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
