#!/usr/bin/env python3
"""Prepara TinyStories y tokenizer local, con revisiones y hashes verificables."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from typing import Iterator

import yaml


def prepare(cfg: dict) -> None:
    """Descarga en streaming cada split y guarda IDs por historia y manifiesto."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    root = Path(cfg['output'])
    if root.is_absolute() or '..' in root.parts:
        raise ValueError('Usar una salida relativa dentro del proyecto')
    train_stories = cfg['train_stories']
    if (cfg.get('test_stories', 0) < 0 or cfg['validation_stories'] < 1
            or (train_stories is not None and train_stories < 1)):
        raise ValueError('Número de historias inválido')
    if (root / 'manifest.json').exists():
        raise FileExistsError('Ya existe un cache. Reutilizarlo o escoger otra salida en configs/.')
    root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    dataset_sha = api.dataset_info(cfg['dataset_id'], revision=cfg['dataset_revision']).sha
    tokenizer_sha = api.model_info(cfg['tokenizer_id'], revision=cfg['tokenizer_revision']).sha
    tokenizer = AutoTokenizer.from_pretrained(cfg['tokenizer_id'], revision=tokenizer_sha)
    tokenizer.save_pretrained(root / 'tokenizer')
    hashes = {}
    counts = {}
    seen = set()
    def tokenized(split: str) -> Iterator[list[int]]:
        stream = load_dataset(cfg['dataset_id'], revision=dataset_sha, split=split, streaming=True)
        for row in stream:
            text = row['text']
            digest = hashlib.sha256(text.encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            if len(ids) >= 2:
                yield ids

    def write_split(name: str, stories: Iterator[list[int]], limit: int | None) -> None:
        path = root / f'{name}.json'
        temporary = path.with_suffix('.tmp')
        count = 0
        with temporary.open('wb') as output:
            output.write(b'[')
            for ids in islice(stories, limit):
                output.write(b',\n' if count else b'\n')
                output.write(json.dumps(ids).encode('ascii'))
                count += 1
            output.write(b'\n]\n')
        if not count or (limit is not None and count != limit):
            raise ValueError(f'No hay suficientes historias en {name}')
        with temporary.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        temporary.replace(path)
        counts[name] = count
        print(f'{name}: {count:,} historias', flush=True)

    write_split('train', tokenized('train'), train_stories)
    validation = tokenized('validation')
    write_split('validation', validation, cfg['validation_stories'])
    if cfg.get('test_stories', 0):
        write_split('test', validation, cfg['test_stories'])
    manifest = {'dataset_id': cfg['dataset_id'], 'dataset_revision': dataset_sha, 'tokenizer_id': cfg['tokenizer_id'], 'tokenizer_revision': tokenizer_sha, 'vocab_size': len(tokenizer), 'eos_id': tokenizer.eos_token_id, 'hashes': hashes, 'tokenizer_hashes': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (root / 'tokenizer').iterdir() if path.is_file()}, 'counts': counts, 'selection': 'primeras historias únicas por split oficial, sin shuffle; test es la continuación reservada de validation' if cfg.get('test_stories') else 'primeras historias únicas por split oficial, sin shuffle'}
    if train_stories is None:
        manifest['selection'] += '; split oficial de train agotado'
    manifest['story_layout'] = 'one_per_line'
    temporary = root / 'manifest.tmp'
    temporary.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temporary.replace(root / 'manifest.json')
    print(f'Preparado: {root}. Conservar manifest.json para reproducir las revisiones exactas.')


def main() -> None:
    """Lee configuración de preparación y genera el cache una única vez."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/datos/prepare_c_256.yaml'))
    args = parser.parse_args()
    prepare(yaml.safe_load(args.config.read_text()))


if __name__ == '__main__':
    main()
