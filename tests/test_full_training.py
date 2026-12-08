"""Contratos del experimento completo: reanudación, acumulación y datos reservados."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from src.data.text import ByteTokenizer, load_text, windows
from src.training.full import run_full


@pytest.mark.parametrize('method', ['baseline', 'diffusion'])
@pytest.mark.parametrize('precision', ['fp32', 'fp16'])
def test_resume_matches_uninterrupted(method: str, precision: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Interrumpir a mitad de ronda reproduce pesos, optimizadores, RNG y próxima época."""
    cfg = yaml.safe_load(Path('configs/e/full_smoke.yaml').read_text())
    if precision == 'fp16':
        if not torch.cuda.is_available():
            pytest.skip('FP16 resume requiere CUDA')
        gpu = yaml.safe_load(Path('configs/e/full_baseline.yaml').read_text())
        cfg['entrenamiento'].update({key: gpu['entrenamiento'][key] for key in ('device', 'precision')})
    fixture = Path(cfg['datos']['path'])
    shutil.copy(fixture, tmp_path / 'stories.jsonl')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('src.training.full.abrir_run', lambda cfg: None)
    cfg['datos']['path'] = 'stories.jsonl'
    cfg['modelo']['method'] = method
    cfg['salida']['directory'] = 'uninterrupted'
    run_full(cfg)
    expected = torch.load('uninterrupted/last.pt', weights_only=True)
    cfg['salida']['directory'] = 'resumed'
    run_full(cfg, stop_after=cfg['entrenamiento']['checkpoint_every'] + 1)
    with Path('resumed/steps.jsonl').open('a') as file:
        file.write('{"step":')  # Simular escritura cortada al interrumpirse el proceso.
    run_full(cfg, resume=Path('resumed/last.pt'))
    actual = torch.load('resumed/last.pt', weights_only=True)
    assert expected['updates'] == actual['updates']
    assert expected['tokens_per_block'] == actual['tokens_per_block']
    assert expected['stream']['epoch'] > 0
    assert actual['stream']['position'] == expected['stream']['position']
    assert torch.equal(actual['stream']['order'], expected['stream']['order'])
    assert torch.equal(actual['rng']['torch'], expected['rng']['torch'])
    for name, tensor in expected['model'].items():
        assert torch.equal(tensor, actual['model'][name]), name
    for opt_a, opt_b in zip(expected['optimizers'], actual['optimizers'], strict=True):
        for index, state in opt_a['state'].items():
            for name, value in state.items():
                assert torch.equal(value, opt_b['state'][index][name])
    with pytest.raises(FileExistsError):
        run_full(cfg)
    altered = copy.deepcopy(cfg)
    altered['modelo']['noise']['max'] *= 2
    with pytest.raises(ValueError, match='incompatible'):
        run_full(altered, resume=Path('resumed/last.pt'))


@pytest.mark.parametrize(('story_limit', 'expected_train'), [(7, 7), (None, 8)])
def test_reserved_cache_and_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       story_limit: int | None, expected_train: int) -> None:
    """La preparación reserva test de validation y el evaluador exporta resultados ciegos."""
    from scripts.prepare_pilot import prepare
    from scripts.evaluate_full import run_evaluation
    fixture_cfg = yaml.safe_load(Path('configs/e/full_smoke.yaml').read_text())
    rows = [json.loads(line) for line in Path(fixture_cfg['datos']['path']).read_text().splitlines()]
    rows.append(next(row for row in rows if row['split'] == 'train'))
    tokenizer = ByteTokenizer()
    tokenizer.eos_token_id = fixture_cfg['datos']['eos_id']
    # Adaptador offline para probar el contrato de cache sin descargas.
    class LocalTokenizer(ByteTokenizer):
        """Tokenizer simulado que implementa la interfaz de preparación."""
        eos_token_id = tokenizer.eos_token_id

        def __len__(self) -> int:
            return fixture_cfg['modelo']['vocab_size']

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return super().encode(text)

        def save_pretrained(self, path: Path) -> None:
            path.mkdir()
            (path / 'tokenizer.json').write_text('{}')

    local = LocalTokenizer()
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: local)))
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_dataset=lambda *a, split, **kw: [row for row in rows if row['split'] == split]))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=lambda: SimpleNamespace(dataset_info=lambda *a, **kw: SimpleNamespace(sha='dataset-sha'), model_info=lambda *a, **kw: SimpleNamespace(sha='tokenizer-sha'))))
    monkeypatch.chdir(tmp_path)
    prepare({'output':'cache', 'dataset_id':'fixture', 'dataset_revision':'main', 'tokenizer_id':'fixture',
             'tokenizer_revision':'main', 'train_stories':story_limit, 'validation_stories':1, 'test_stories':1})
    manifest = json.loads(Path('cache/manifest.json').read_text())
    assert manifest['counts'] == {'train':expected_train,'validation':1,'test':1}
    validation = json.loads(Path('cache/validation.json').read_text())
    test = json.loads(Path('cache/test.json').read_text())
    assert validation != test
    cfg = fixture_cfg
    cfg['datos'].update(source='cache',path='cache',tokenizer_id='fixture',validation_stories=1,test_stories=1)
    cfg['datos']['train_stories'] = story_limit
    stories = json.loads(Path('cache/train.json').read_text())
    expected = windows(stories, cfg['datos']['sequence_length'], cfg['datos']['pad_id'])
    read_bytes = Path.read_bytes

    def reject_bulk_train_read(path: Path) -> bytes:
        if path.name == 'train.json':
            pytest.fail('La caché nueva debe cargar train por partes')
        return read_bytes(path)

    with monkeypatch.context() as context:
        context.setattr(Path, 'read_bytes', reject_bulk_train_read)
        streamed, _, _, _ = load_text(cfg)
    for actual, expected_tensor in zip(streamed.dataset.tensors, expected, strict=True):
        assert torch.equal(actual, expected_tensor)
    cfg['datos']['train_stories'] = expected_train
    capped_train, _, _, _ = load_text(cfg)
    assert torch.equal(streamed.dataset.tensors[0], capped_train.dataset.tensors[0])
    cfg['datos']['train_stories'] = story_limit
    monkeypatch.setattr('src.training.full.abrir_run', lambda cfg: None)
    cfg['salida']['directory']='trained'
    run_full(cfg, stop_after=1)
    settings = {'device':'cpu','precision':'fp32','cpu_threads':1,'output':'evaluation',
                'checkpoints':['trained/last.pt'],'data_path':'cache','test_stories':1,'max_batches':1,
                'batch_size':1,'prompt_count':1,'prompt_tokens':2,'max_new_tokens':2,
                'seeds':[cfg['generacion']['seed']], 'steps_per_block':cfg['modelo']['noise']['steps_per_block'],
                'clamp':True,'evaluation_seed':cfg['evaluacion']['seed']}
    run_evaluation(settings)
    assert len(Path('evaluation/generations.jsonl').read_text().splitlines()) == 1
    assert 'model' not in Path('evaluation/blind_ratings.csv').read_text().splitlines()[0]
    summary = json.loads(Path('evaluation/summary.json').read_text())
    assert 'perplexity' not in summary[0]['metrics']
    monkeypatch.setattr('src.models.language.LanguageModel.generate', lambda *a, **kw: pytest.fail('No repetir generaciones ya guardadas'))
    run_evaluation(settings, resume=True)
    assert len(Path('evaluation/generations.jsonl').read_text().splitlines()) == 1
    # Corromper un artefacto reservado debe fallar antes de evaluarlo.
    Path('cache/test.json').write_text('[]')
    with pytest.raises(ValueError, match='Hash incorrecto'):
        load_text(cfg, validation_split='test')


def test_missing_cache_leaves_output_available(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un arranque sin manifiesto puede repetirse una vez preparada la caché."""
    cfg = yaml.safe_load(Path('configs/e/full_smoke.yaml').read_text())
    cfg['datos'].update(source='cache', path='missing_cache')
    cfg['salida']['directory'] = 'fresh_run'
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match='manifest.json'):
        run_full(cfg)
    assert not Path('fresh_run').exists()


@pytest.mark.parametrize('method', ['baseline', 'diffusion'])
def test_accumulation_matches_effective_batch(method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Acumular microbatches con padding equivale a una actualización del batch completo."""
    cfg = yaml.safe_load(Path('configs/e/full_smoke.yaml').read_text())
    shutil.copy(Path(cfg['datos']['path']), tmp_path / 'stories.jsonl')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('src.training.full.abrir_run', lambda cfg: None)
    cfg['datos']['path'] = 'stories.jsonl'
    cfg['modelo']['method'] = method
    if method == 'diffusion':
        from src.models.language import LanguageModel
        original = LanguageModel.forward

        def fixed_noise(self: LanguageModel, tokens: torch.Tensor, block: int | None = None,
                        sigma: torch.Tensor | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
            """Fija las realizaciones para comparar el mismo objetivo estocástico."""
            sigma = torch.full((tokens.size(0),), self.cfg['noise']['max'], device=tokens.device)
            noise = torch.zeros_like(self.embedding(tokens))
            return original(self, tokens, block=block, sigma=sigma, noise=noise)

        monkeypatch.setattr(LanguageModel, 'forward', fixed_noise)
    cfg['salida']['directory'] = 'accumulated'
    run_full(cfg, stop_after=1)
    expected = torch.load('accumulated/last.pt', weights_only=True)
    cfg['datos']['batch_size'] *= cfg['entrenamiento']['gradient_accumulation_steps']
    cfg['entrenamiento']['gradient_accumulation_steps'] = 1
    cfg['salida']['directory'] = 'combined'
    run_full(cfg, stop_after=1)
    actual = torch.load('combined/last.pt', weights_only=True)
    assert expected['tokens_per_block'] == actual['tokens_per_block']
    for name, value in expected['model'].items():
        assert torch.allclose(value, actual['model'][name], atol=1e-6, rtol=1e-5), name


@pytest.mark.parametrize('method', ['baseline', 'diffusion'])
def test_dataset_epoch_covers_every_window_once(method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Una época termina sin repetir ventanas ni omitir el último batch parcial; resume coincide."""
    from src.training.full import BatchStream
    cfg = yaml.safe_load(Path('configs/e/full_epoch_smoke.yaml').read_text())
    shutil.copy(Path(cfg['datos']['path']), tmp_path / 'stories.jsonl')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('src.training.full.abrir_run', lambda cfg: None)
    cfg['datos']['path'] = 'stories.jsonl'
    cfg['modelo']['method'] = method
    cfg['entrenamiento']['max_train_seconds'] = None
    cfg['presupuesto']['total_seconds'] = None
    cfg['salida']['directory'] = 'whole_dataset'
    visited = []
    original = BatchStream.next

    def record_batch(self: BatchStream) -> tuple[torch.Tensor, torch.Tensor]:
        """Registra índices reales para detectar omisiones y repeticiones."""
        result = original(self)
        visited.extend(self.order[self.position - len(result[0]):self.position].tolist())
        return result

    monkeypatch.setattr(BatchStream, 'next', record_batch)
    report = run_full(cfg)
    assert sorted(visited) == list(range(report['training_windows']))
    assert report['epochs_completed'] == cfg['entrenamiento']['epochs']
    assert report['completed_steps']
    assert report['budget_met'] is None
    expected = torch.load('whole_dataset/last.pt', weights_only=True)
    cfg['salida']['directory'] = 'resumed_epoch'
    run_full(cfg, stop_after=1)
    run_full(cfg, resume=Path('resumed_epoch/last.pt'))
    actual = torch.load('resumed_epoch/last.pt', weights_only=True)
    for name, value in expected['model'].items():
        assert torch.equal(value, actual['model'][name])


def test_intermediate_checkpoints_survive_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarda dos estados para evaluación a lo largo de la época, también al reanudar."""
    from src.models.factory import construir_modelo

    cfg = yaml.safe_load(Path('configs/e/full_epoch_smoke.yaml').read_text())
    shutil.copy(Path(cfg['datos']['path']), tmp_path / 'stories.jsonl')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('src.training.full.abrir_run', lambda cfg: None)
    cfg['datos']['path'] = 'stories.jsonl'
    cfg['modelo']['method'] = 'baseline'
    cfg['entrenamiento']['intermediate_checkpoints'] = 2
    output = Path(cfg['salida']['directory'])
    first = output / 'checkpoint_step_000003.pt'
    second = output / 'checkpoint_step_000005.pt'

    run_full(cfg, stop_after=3)
    assert sorted(output.glob('checkpoint_step_*.pt')) == [first]
    first_payload = first.read_bytes()
    interrupted = torch.load(output / 'last.pt', weights_only=True)

    report = run_full(cfg, resume=output / 'last.pt')
    assert report['step'] == 7
    assert sorted(output.glob('checkpoint_step_*.pt')) == [first, second]
    assert first.read_bytes() == first_payload
    for path, step in ((first, 3), (second, 5)):
        saved = torch.load(path, weights_only=True)
        assert saved['step'] == step
        assert saved['metadata'] == interrupted['metadata']
        assert 'optimizers' not in saved
        construir_modelo(saved['config']).load_state_dict(saved['model'])
        if path == first:
            for name, value in interrupted['model'].items():
                assert torch.equal(saved['model'][name], value)
    assert (output / 'best.pt').is_file()


@pytest.mark.parametrize('change', ['none', 'tokenizer', 'train', 'overlap'])
@pytest.mark.parametrize('linewise_training', [False, True])
def test_external_test_cache_validation(tmp_path: Path, change: str, linewise_training: bool) -> None:
    """El test externo exige tokenizer idéntico, train verificable y ausencia de solapamiento."""
    import hashlib
    from scripts.evaluate_full import validate_external_test_cache

    stories = [[2, 3, 1], [4, 5, 1]]
    (tmp_path / 'train.json').write_bytes(b'[\n[2, 3, 1],\n[4, 5, 1]\n]\n')
    (tmp_path / 'test.json').write_text(json.dumps([stories[0]] if change == 'overlap' else [[6, 7, 1]]))
    metadata = dict(dataset_id='fixture', dataset_revision='dataset-sha', tokenizer_id='fixture',
                    tokenizer_revision='tokenizer-sha', vocab_size=258, eos_id=1,
                    tokenizer_hashes={'tokenizer.json': 'hash'}, counts={'train': 1},
                    hashes={'train': hashlib.sha256(json.dumps(stories[:1]).encode()).hexdigest()})
    if linewise_training:
        metadata['story_layout'] = 'one_per_line'
        metadata['hashes']['train'] = hashlib.sha256(b'[\n[2, 3, 1]\n]\n').hexdigest()
    evaluation = copy.deepcopy(metadata)
    evaluation['story_layout'] = 'one_per_line'
    if change == 'tokenizer':
        evaluation['tokenizer_revision'] = 'other'
    if change == 'train':
        metadata['hashes']['train'] = 'wrong'
    if change == 'none':
        validate_external_test_cache(metadata, evaluation, tmp_path)
    else:
        with pytest.raises(ValueError):
            validate_external_test_cache(metadata, evaluation, tmp_path)


def _sequential_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Diffusion de una época sobre la fixture, sin límite de tiempo."""
    cfg = yaml.safe_load(Path('configs/e/full_epoch_smoke.yaml').read_text())
    shutil.copy(Path(cfg['datos']['path']), tmp_path / 'stories.jsonl')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('src.training.full.abrir_run', lambda cfg: None)
    cfg['datos']['path'] = 'stories.jsonl'
    cfg['modelo']['method'] = 'diffusion'
    cfg['entrenamiento']['max_train_seconds'] = None
    cfg['presupuesto']['total_seconds'] = None
    return cfg


def _record_blocks(monkeypatch: pytest.MonkeyPatch) -> dict[int, list[int]]:
    """Ventanas (en orden) con las que se entrena cada bloque."""
    import src.training.full as full
    seen: dict[int, list[int]] = {}
    pending: list[list[int]] = []
    original_take, original_loss = full.take_update, full.loss_for

    def take(stream, accumulation, epoch_mode, materialize=True):
        start = stream.position if stream.position < len(stream.order) else 0
        result = original_take(stream, accumulation, epoch_mode, materialize)
        if materialize:
            pending.append(stream.order[start:stream.position].tolist())
        return result

    def loss(model, tokens, valid, block, cfg, sigma=None):
        if pending:
            seen.setdefault(block, []).extend(pending.pop(0))
        return original_loss(model, tokens, valid, block, cfg, sigma)

    monkeypatch.setattr(full, 'take_update', take)
    monkeypatch.setattr(full, 'loss_for', loss)
    return seen


def test_sequential_split_matches_interleaved_assignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Por fases con 1/3: cada bloque recibe exactamente los mismos datos y en el mismo orden que intercalado."""
    cfg = _sequential_cfg(tmp_path, monkeypatch)
    seen = _record_blocks(monkeypatch)
    cfg['salida']['directory'] = 'interleaved'
    interleaved = run_full(cfg)
    expected = {block: list(ids) for block, ids in seen.items()}
    seen.clear()
    cfg['entrenamiento'].update(block_schedule='sequential', block_data='split')
    cfg['salida']['directory'] = 'sequential'
    report = run_full(cfg)
    assert seen == expected
    assert sorted(i for ids in seen.values() for i in ids) == list(range(report['training_windows']))
    assert report['updates_per_block'] == interleaved['updates_per_block']
    assert report['epochs_completed'] == [1.0, 1.0, 1.0] and report['completed_steps']
    blocks = [json.loads(line)['block'] for line in Path('sequential/steps.jsonl').read_text().splitlines()]
    assert blocks == sorted(blocks)
    assert {'loss', 'loss_sigma_max', 'loss_block_2'} <= set(report['validation'])
    best = torch.load('sequential/best.pt', weights_only=True)
    assert set(best['model']) == set(torch.load('sequential/last.pt', weights_only=True)['model'])


def test_sequential_full_epoch_per_block_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Época completa por bloque: todos ven todas las ventanas; interrumpir en la fase 1 reanuda exacto."""
    cfg = _sequential_cfg(tmp_path, monkeypatch)
    cfg['entrenamiento'].update(block_schedule='sequential', block_data='full', intermediate_checkpoints=2)
    seen = _record_blocks(monkeypatch)
    cfg['salida']['directory'] = 'uninterrupted'
    report = run_full(cfg)
    order = seen[0]
    assert sorted(order) == list(range(report['training_windows']))
    assert seen[1] == order and seen[2] == order
    assert len(set(report['updates_per_block'])) == 1
    steps_per_block = report['updates_per_block'][0]
    assert report['target_steps'] == 3 * steps_per_block
    snapshots = [f'checkpoint_step_{step:06d}.pt' for step in (steps_per_block, 2 * steps_per_block)]
    assert sorted(path.name for path in Path('uninterrupted').glob('checkpoint_step_*.pt')) == snapshots
    expected = torch.load('uninterrupted/last.pt', weights_only=True)
    cfg['salida']['directory'] = 'resumed'
    interrupted = run_full(cfg, stop_after=steps_per_block + 1)
    assert interrupted['validation'] is None and not interrupted['completed_steps']
    run_full(cfg, resume=Path('resumed/last.pt'))
    assert sorted(path.name for path in Path('resumed').glob('checkpoint_step_*.pt')) == snapshots
    actual = torch.load('resumed/last.pt', weights_only=True)
    assert actual['updates'] == expected['updates']
    for name, value in expected['model'].items():
        assert torch.equal(value, actual['model'][name]), name
    for name, value in torch.load('uninterrupted/best.pt', weights_only=True)['model'].items():
        assert torch.equal(value, torch.load('resumed/best.pt', weights_only=True)['model'][name]), name


@pytest.mark.parametrize(('block_data', 'expected_steps'), [('split', [[2, 2, 2], [4, 4, 3]]),
                                                            ('full', [[5, 5, 5], [10, 10, 10]])])
def test_assemble_matched_block_checkpoints(block_data: str, expected_steps: list[list[int]],
                                           tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cada modelo intermedio contiene el estado de todos los bloques en su propio hito."""
    from src.models.factory import construir_modelo
    from src.training import full

    cfg = _sequential_cfg(tmp_path, monkeypatch)
    cfg['entrenamiento'].update(block_schedule='sequential', block_data=block_data, epochs=2,
                                intermediate_checkpoints=2, intermediate_checkpoint_scope='block')
    output = Path(cfg['salida']['directory'])
    snapshots = {}
    original_save = full.save_checkpoint

    def save(path: Path, state: dict) -> None:
        if state['format'] == 'block-v1':
            snapshots[state['block'], state['local_step']] = {
                name: value.clone() for name, value in state['model'].items()
            }
        original_save(path, state)

    monkeypatch.setattr(full, 'save_checkpoint', save)
    run_full(cfg, stop_after=expected_steps[0][0])
    assert snapshots
    assert not list(output.glob('checkpoint_milestone_*.pt'))
    run_full(cfg, resume=output / 'last.pt')
    assert len(snapshots) == 6
    final = torch.load(output / 'last.pt', weights_only=True)
    for milestone, block_steps in enumerate(expected_steps, 1):
        assembled = torch.load(output / f'checkpoint_milestone_{milestone:02d}.pt', weights_only=True)
        assert assembled['block_steps'] == block_steps
        assert assembled['step'] == sum(block_steps)
        construir_modelo(cfg).load_state_dict(assembled['model'])
        assert torch.equal(assembled['model']['embedding.weight'], final['model']['embedding.weight'])
        for block, step in enumerate(block_steps):
            for name, value in snapshots[block, step].items():
                assert torch.equal(assembled['model'][f'blocks.{block}.{name}'], value)


def test_block_plan_rejects_invalid_combinations() -> None:
    """Época completa por bloque solo existe en modo secuencial; baseline no tiene bloques."""
    from src.training.full import block_plan
    with pytest.raises(ValueError):
        block_plan({'block_schedule': 'interleaved', 'block_data': 'full', 'max_steps': 6}, 3, 4, 1)
    with pytest.raises(ValueError):
        block_plan({'block_schedule': 'sequential', 'block_data': 'split', 'max_steps': 6}, 1, 4, 1)
    plan = block_plan({'block_schedule': 'sequential', 'block_data': 'full', 'max_steps': 6}, 3, 4, 2)
    assert plan['data_updates'] == 8 and plan['total_updates'] == 24 and plan['lr_horizon'] == 8
