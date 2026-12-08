#!/usr/bin/env python3
"""Entrada única: --smoke (A), --config configs/overfit.yaml (B), configs/c|d/*.yaml (C/D) o configs/e/*.yaml (E) o configs/f/*.yaml (F)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.training.probes import run_probe


def cargar_config(ruta: Path) -> dict:
    """Lee un YAML; los hiperparámetros se declaran exclusivamente en configs/."""
    with ruta.open(encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def main() -> int:
    """Ejecuta una prueba y devuelve error cuando falla su criterio de aceptación."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', type=Path, help='Checkpoint full-v1 del experimento E')
    args = parser.parse_args()
    if not args.smoke and args.config is None:
        parser.error('usar --smoke o --config <ruta>')
    cfg = cargar_config(Path('configs/smoke.yaml') if args.smoke else args.config)
    if cfg['experimento']['prueba'] == 'E':
        from src.training.full import run_full
        run_full(cfg, resume=args.resume)
        return 0
    if args.resume:
        parser.error('--resume solo está disponible para experimento E')
    report = run_probe(cfg)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
