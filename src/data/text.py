"""Datos de texto locales y artefactos tokenizados, sin mezclar historias entre splits."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Iterator, Protocol

import torch
from torch.utils.data import DataLoader, TensorDataset


class TextTokenizer(Protocol):
    """Operaciones mínimas comunes al tokenizer de bytes y Hugging Face."""

    def encode(self, text: str) -> list[int]:
        """Codifica texto como IDs de tokens."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Recupera texto desde IDs de tokens."""
        ...


class ByteTokenizer:
    """Tokenizer UTF-8 para pruebas offline; 0 es padding y 1 es EOS."""

    def encode(self, text: str) -> list[int]:
        """Codifica bytes con desplazamiento de dos IDs."""
        return [byte + 2 for byte in text.encode('utf-8')]

    def decode(self, ids: list[int]) -> str:
        """Decodifica omitiendo tokens especiales."""
        return bytes(i - 2 for i in ids if 2 <= i < 258).decode('utf-8', errors='replace')


def windows(stories: list[list[int]], length: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fragmenta cada historia por separado, conservando un token adicional para baseline."""
    rows, masks = [], []
    for story in stories:
        for start in range(0, len(story) - 1, length):
            row = story[start:start + length + 1]
            if len(row) >= 2:
                masks.append([True] * len(row) + [False] * (length + 1 - len(row)))
                rows.append(row + [pad] * (length + 1 - len(row)))
    if not rows:
        raise ValueError('No hay historias con al menos dos tokens')
    return torch.tensor(rows, dtype=torch.long), torch.tensor(masks, dtype=torch.bool)


def story_lines(path: Path) -> Iterator[list[int]]:
    """Itera los registros de una caché JSON con una historia por línea."""
    with path.open('rb') as stream:
        if stream.readline().strip() != b'[':
            raise ValueError(f'Formato inválido en {path}')
        for line in stream:
            record = line.strip()
            if record == b']':
                break
            yield json.loads(record.removesuffix(b','))


def _cached_windows(path: Path, limit: int, length: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Dos pasadas permiten reservar los tensores finales sin duplicarlos en RAM.
    with closing(story_lines(path)) as stories:
        count = sum(max(0, (len(story) + length - 2) // length)
                    for story in islice(stories, limit))
    if not count:
        raise ValueError('No hay historias con al menos dos tokens')
    tokens = torch.empty((count, length + 1), dtype=torch.long)
    masks = torch.empty(tokens.shape, dtype=torch.bool)
    position = 0
    with closing(story_lines(path)) as stories:
        selected = islice(stories, limit)
        while chunk := list(islice(selected, 4096)):
            usable = [story for story in chunk if len(story) >= 2]
            if usable:
                token_chunk, mask_chunk = windows(usable, length, pad)
                end = position + len(token_chunk)
                tokens[position:end] = token_chunk
                masks[position:end] = mask_chunk
                position = end
    return tokens, masks


def load_text(cfg: dict, validation_split: str = 'validation') -> tuple[DataLoader, DataLoader, TextTokenizer, dict]:
    """Carga fixture o cache de TinyStories; verifica integridad y vocabulario."""
    data = cfg['datos']
    stream_cache = False
    if data['source'] == 'fixture':
        path = Path(data['path'])
        records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        tokenizer = ByteTokenizer()
        groups = {split: [tokenizer.encode(row['text']) + [data['eos_id']] for row in records if row['split'] == split] for split in ('train', 'validation')}
        metadata = {'source': 'authored_fixture', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    elif data['source'] == 'cache':
        from transformers import AutoTokenizer
        root = Path(data['path'])
        metadata = json.loads((root / 'manifest.json').read_text())
        expected = cfg['modelo']
        if metadata['vocab_size'] != expected['vocab_size'] or metadata['tokenizer_id'] != data['tokenizer_id']:
            raise ValueError('Cache y configuración del tokenizer incompatibles')
        for name, digest in metadata['tokenizer_hashes'].items():
            if hashlib.sha256((root / 'tokenizer' / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Hash incorrecto en tokenizer/{name}')
        stream_cache = metadata.get('story_layout') == 'one_per_line'
        groups = {}
        if not stream_cache:
            for split in dict.fromkeys(('train', validation_split)):
                payload = (root / f'{split}.json').read_bytes()
                if hashlib.sha256(payload).hexdigest() != metadata['hashes'][split]:
                    raise ValueError(f'Hash incorrecto en {split}')
                groups[split] = json.loads(payload)
        tokenizer = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    else:
        raise ValueError('source debe ser fixture o cache')
    loaders = []
    for split in ('train', validation_split):
        if stream_cache:
            path = root / f'{split}.json'
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != metadata['hashes'][split]:
                    raise ValueError(f'Hash incorrecto en {split}')
        available = metadata['counts'][split] if stream_cache else len(groups[split])
        limit = data[f'{split}_stories']
        if split == 'train' and limit is None:
            limit = available
        if not 0 < limit <= available:
            raise ValueError(f'Número de historias inválido para {split}')
        if stream_cache:
            tensor, valid = _cached_windows(path, limit, data['sequence_length'], data['pad_id'])
        else:
            tensor, valid = windows(groups[split][:limit], data['sequence_length'], data['pad_id'])
        if tensor.max() >= cfg['modelo']['vocab_size']:
            raise ValueError('ID fuera del vocabulario')
        loaders.append(DataLoader(TensorDataset(tensor, valid), batch_size=data['batch_size'], shuffle=split == 'train', num_workers=data['num_workers']))
    return loaders[0], loaders[1], tokenizer, metadata
