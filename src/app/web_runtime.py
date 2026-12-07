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

    def catalogue(self) -> list[dict]:
        """Describe model choices while leaving all weights unloaded."""
        groups = self.settings.get('groups', {})
        models = []
        for alias, model in self.models.items():
            missing = self._missing(model)
            group = model.get('group', '')
            models.append({'id': alias, 'label': model.get('label', alias),
                           'group': groups.get(group, group), 'description': model['description'],
                           'available': missing is None, 'unavailable_reason': missing})
        return models

    def generate(self, alias: str, prompt: str, seed: int, max_new_tokens: int) -> dict:
        """Generate one continuation using the existing evaluation sampler."""
        model = self.models[alias]
        missing = self._missing(model)
        if missing:
            raise CheckpointUnavailable(missing)
        with self._lock:
            load_seconds = None
            if self._generator is None or self._active_alias != alias:
                self._generator = None
                self._active_alias = None
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                start = perf_counter()
                settings = self.settings | {
                    'tokenizer_path': model.get('tokenizer_path') or self.settings['tokenizer_path']}
                try:
                    self._generator = CheckpointGenerator(local_path(model['checkpoint']), settings, self.device)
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
