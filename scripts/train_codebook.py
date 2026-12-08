#!/usr/bin/env python3
"""Etapa 1 del codebook propio: entrena un AR pequeño con embedding libre y lo exporta.

    python scripts/train_codebook.py --config configs/d/codebook_small_ar.yaml
    python scripts/train_codebook.py --config configs/d/codebook_small_ar.yaml --export-only

El fichero resultante tiene el formato de scripts/export_codebook.py y se usa en
modelo.codebook de cualquier experimento, donde queda congelado.
"""
from __future__ import annotations

import argparse
import json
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
    directory = Path(train_cfg['salida']['directory'])
    full_epoch = train_cfg['experimento']['prueba'] == 'E'
    checkpoint = directory / ('last.pt' if full_epoch else 'checkpoint.pt')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if full_epoch:
        report_path = directory / 'report.json'
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if not report.get('completed_steps') or report['step'] != saved['step']:
            raise ValueError('La etapa 1 requiere un entrenamiento completo antes de exportar')
    if saved['config']['modelo']['method'] != 'baseline' or saved['config']['modelo']['freeze_codebook']:
        raise ValueError('La etapa 1 debe ser un baseline con codebook entrenable')
    metadata = saved['metadata']
    source = {'kind': 'trained', 'train_config': train_config, 'checkpoint_sha256': file_sha256(checkpoint),
              'num_hidden_layers': saved['config']['modelo']['num_hidden_layers'], 'updates': saved['updates'],
              'tokenizer_id': metadata.get('tokenizer_id'), 'tokenizer_revision': metadata.get('tokenizer_revision')}
    if full_epoch:
        source.update(train_stories=saved['config']['datos']['train_stories'],
                      dataset_revision=metadata.get('dataset_revision'))
    weight = saved['model']['embedding.weight'].float().contiguous()
    if full_epoch and output.exists():
        existing = torch.load(output, map_location='cpu', weights_only=True)
        if existing['source'] == source and torch.equal(existing['weight'], weight):
            print(f'codebook ya exportado -> {output}', flush=True)
            return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    torch.save({'weight': weight, 'source': source}, temporary)
    temporary.replace(output)
    print(f'codebook -> {output}\nsha256: {file_sha256(output)}', flush=True)
    return output


def main() -> int:
    """Entrena la etapa 1 (salvo --export-only) y exporta el codebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/d/codebook_small_ar.yaml'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--export-only', action='store_true', help='Reutiliza el checkpoint de la etapa 1')
    mode.add_argument('--resume', action='store_true', help='Reanuda la etapa 1 en modo época (E)')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    train_cfg = yaml.safe_load(Path(cfg['train_config']).read_text(encoding='utf-8'))
    full_epoch = train_cfg['experimento']['prueba'] == 'E'
    if args.resume and not full_epoch:
        parser.error('--resume requiere una configuración de etapa 1 en modo época (E)')
    if not args.export_only:
        if full_epoch:
            from src.training.full import run_full

            directory = Path(train_cfg['salida']['directory'])
            checkpoint = directory / 'last.pt'
            report_path = directory / 'report.json'
            report = json.loads(report_path.read_text()) if args.resume and report_path.is_file() else {}
            if not (report.get('completed_steps') and report.get('config') == train_cfg and checkpoint.is_file()):
                run_full(train_cfg, resume=checkpoint if args.resume and checkpoint.is_file() else None)
        else:
            from src.training.probes import run_probe

            if not run_probe(train_cfg)['passed']:
                raise RuntimeError('La etapa 1 no cumple su criterio de aceptación')
    export_trained(train_cfg, cfg['train_config'], Path(cfg['output']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
