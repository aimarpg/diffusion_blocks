"""Checkpoint selection and serialized inference for the browser demo."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import pickle
from threading import Lock
from time import perf_counter

import torch

from scripts.download_models import download_asset, matches
from src.app.generate import CheckpointGenerator, local_path, select_device

LOGGER = logging.getLogger(__name__)


class CheckpointUnavailable(Exception):
    """The selected checkpoint or tokenizer files are missing."""


class WebRuntime:
    """Keep the current generator loaded and serialize access to the shared RNG."""

    def __init__(self, settings: dict, web: dict) -> None:
        self.settings = settings
        self.models = settings['models']
        self.device = select_device(settings['device'])
        self.tokenizer_files = web.get('tokenizer_files', ())
        self.release_cache = local_path(web.get('release_cache', 'runs/web_model_cache'))
        self._downloads: dict[str, dict] = {}
        self._lock = Lock()
        self._active_alias: str | None = None
        self._generator: CheckpointGenerator | None = None
        torch.set_num_threads(settings['cpu_threads'])

    def _missing(self, model: dict) -> str | None:
        if not local_path(model['checkpoint']).is_file():
            return 'Checkpoint missing. Restore the model assets on the server.'
        tokenizer = model.get('tokenizer_path', self.settings['tokenizer_path'])
        if tokenizer is not None:
            folder = local_path(tokenizer)
            if not folder.is_dir() or any(not (folder / local_path(name)).is_file()
                                          for name in self.tokenizer_files):
                return 'Tokenizer files missing. Restore the matching tokenizer on the server.'
        return None

    def _release_paths(self, model: dict) -> tuple[Path, Path, Path, Path]:
        release = model['release']
        return (
            local_path(model['checkpoint']),
            local_path(self.release_cache / release['tag'] / release['asset']['name']),
            local_path(model.get('tokenizer_path') or self.settings['tokenizer_path']),
            local_path(self.release_cache / 'tokenizer'),
        )

    def _release_ready(self, model: dict) -> bool:
        release = model['release']
        checkpoint, cached, tokenizer, cached_tokenizer = self._release_paths(model)
        size = release['asset']['size_bytes']
        has_checkpoint = any(path.is_file() and path.stat().st_size == size for path in (checkpoint, cached))
        return has_checkpoint and any(
            all((folder / Path(asset['path']).name).is_file() for _, asset in release['tokenizer_assets'])
            for folder in (tokenizer, cached_tokenizer)
        )

    def _prepare_release(self, alias: str, model: dict) -> tuple[Path, Path]:
        release = model['release']
        asset = release['asset']
        checkpoint, cached, tokenizer, cached_tokenizer = self._release_paths(model)
        tokenizer_assets = release['tokenizer_assets']
        try:
            if not all(matches(tokenizer / Path(item['path']).name, item) for _, item in tokenizer_assets):
                tokenizer = cached_tokenizer
                for url, item in tokenizer_assets:
                    path = tokenizer / Path(item['path']).name
                    download_asset(item | {'path': str(path)}, url, force=True)
            if not matches(checkpoint, asset):
                checkpoint = cached

                def progress(received: int, total: int) -> None:
                    self._downloads[alias] = {'received': received, 'total': total}

                download_asset(asset | {'path': str(cached)}, release['base_url'], force=True, progress=progress)
        except (OSError, ValueError) as error:
            LOGGER.warning('Could not prepare release checkpoint %s: %s', alias, error)
            raise CheckpointUnavailable('Could not download or verify this model. Check the server log and try again.') from error
        finally:
            self._downloads.pop(alias, None)
        return checkpoint, tokenizer

    def catalogue(self) -> list[dict]:
        """Describe model choices while leaving all weights unloaded."""
        groups = self.settings.get('groups', {})
        models = []
        for alias, model in self.models.items():
            release = model.get('release')
            missing = self._missing(model) if release is None else None
            ready = missing is None if release is None else self._release_ready(model)
            group = model.get('group', '')
            models.append({'id': alias, 'label': model.get('label', alias),
                           'group': groups.get(group, group), 'description': model['description'],
                           'available': missing is None, 'unavailable_reason': missing, 'ready': ready,
                           'release': release['tag'] if release else None,
                           'download': self._downloads.get(alias)})
        return models

    def generate(self, alias: str, prompt: str, seed: int, max_new_tokens: int) -> dict:
        """Generate one continuation using the existing evaluation sampler."""
        model = self.models[alias]
        missing = self._missing(model) if 'release' not in model else None
        if missing:
            raise CheckpointUnavailable(missing)
        with self._lock:
            load_seconds = None
            if self._generator is None or self._active_alias != alias:
                checkpoint = local_path(model['checkpoint'])
                tokenizer = model.get('tokenizer_path') or self.settings['tokenizer_path']
                if 'release' in model:
                    checkpoint, tokenizer = self._prepare_release(alias, model)
                self._generator = None
                self._active_alias = None
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                start = perf_counter()
                settings = self.settings | {'tokenizer_path': tokenizer}
                try:
                    self._generator = CheckpointGenerator(checkpoint, settings, self.device)
                except (OSError, EOFError, KeyError, ValueError, RuntimeError, pickle.UnpicklingError) as error:
                    LOGGER.warning('Could not load checkpoint %s: %s', alias, error)
                    raise CheckpointUnavailable('Could not load this checkpoint. Check the model and tokenizer files.') from error
                self._active_alias = alias
                load_seconds = perf_counter() - start
            result = self._generator.generate(prompt, seed, max_new_tokens)
        return {key: result[key] for key in (
            'checkpoint_sha256', 'method', 'layers', 'device', 'precision', 'seed',
            'max_new_tokens', 'continuation', 'token_ids', 'first_eos_index',
            'generated_tokens', 'seconds', 'tokens_per_second',
        )} | {'model_id': alias, 'load_seconds': load_seconds}


def load_evidence(root: Path) -> dict:
    """Read the fixed comparison reports and associate metrics with checkpoint hashes."""
    comparison = root / 'probe_d_vs_full_dataset_quick'
    report = json.loads((comparison / 'comparison.json').read_text(encoding='utf-8'))
    metrics = []
    for group, directory in [('D', 'probe_d_evaluation_fp32_quick'),
                             ('E', 'full_evaluation_fp32_dataset_quick')]:
        hashes = json.loads((root / directory / 'checkpoint_hashes.json').read_text(encoding='utf-8'))
        for row in report['comparison']:
            variant = row['variant']
            metrics.append({
                'column': f'{group}_{variant}',
                'sha256': hashes[row[f'{group}_checkpoint']],
                'metric': row['metric'], 'value': row[group],
                'perplexity': row[f'{group}_perplexity'],
            })
    with (comparison / 'matched_generations.csv').open(encoding='utf-8', newline='') as file:
        examples = list(csv.DictReader(file))
    return {'metrics': metrics, 'settings': report['settings'],
            'limitations': report['limitations'], 'examples': examples}
