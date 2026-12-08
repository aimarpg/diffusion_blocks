"""Contratos del codebook externo: escala, sustitución aislada y verificaciones de origen."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from src.models.codebook import apply_codebook, file_sha256, prepare_codebook
from src.models.factory import construir_modelo
from src.utils.seed import fijar_seed

SOURCE = {'model_id': 'org/modelo', 'revision': 'abc123', 'weights_file': 'model.safetensors', 'weights_sha256': '0', 'tensor': 'embed'}


@pytest.fixture
def config() -> dict:
    """Configuración smoke (CPU) como base."""
    return yaml.safe_load(Path('configs/smoke.yaml').read_text())


def write_codebook(directory: Path, shape: tuple[int, int]) -> Path:
    """Escribe un codebook sintético con el formato de scripts/export_codebook.py."""
    path = directory / 'codebook.pt'
    torch.save({'weight': torch.randn(*shape) * 3 + 1, 'source': SOURCE}, path)
    return path


def test_prepare_codebook_scales() -> None:
    """rows fija la norma de fila, global el RMS por elemento y center anula la media."""
    weight = torch.randn(100, 16) * 5 + 2
    sigma = 0.25
    rows = prepare_codebook(weight, {'normalize': 'rows'}, sigma)
    assert torch.allclose(rows.norm(dim=1), torch.full((100,), 16 ** 0.5 * sigma), atol=1e-5)
    full = prepare_codebook(weight, {'normalize': 'global'}, sigma)
    assert torch.isclose(full.square().mean().sqrt(), torch.tensor(sigma), atol=1e-6)
    centered = prepare_codebook(weight, {'normalize': 'none', 'center': True}, sigma)
    assert torch.allclose(centered.mean(0), torch.zeros(16), atol=1e-5)
    with pytest.raises(ValueError):
        prepare_codebook(weight, {'normalize': 'otra'}, sigma)


def test_apply_codebook_only_replaces_embedding(config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """El resto de pesos coincide con el modelo aleatorio y el embedding sigue congelado."""
    monkeypatch.chdir(tmp_path)
    shape = (config['modelo']['vocab_size'], config['modelo']['hidden_size'])
    path = write_codebook(Path('.'), shape)
    fijar_seed(config['experimento']['seed'])
    reference = construir_modelo(config)
    external = copy.deepcopy(config)
    external['modelo']['codebook'] = {'path': 'codebook.pt', 'sha256': file_sha256(path), 'normalize': 'rows'}
    fijar_seed(config['experimento']['seed'])
    model = construir_modelo(external)
    info = apply_codebook(model, external, {'tokenizer_id': 'org/modelo', 'tokenizer_revision': 'abc123'})
    expected = prepare_codebook(torch.load(path, weights_only=True)['weight'], external['modelo']['codebook'], config['modelo']['noise']['sigma_data'])
    assert torch.equal(model.embedding.weight, expected)
    assert not model.embedding.weight.requires_grad
    assert info is not None and info['sha256'] == file_sha256(path)
    for key, value in reference.state_dict().items():
        if key != 'embedding.weight':
            assert torch.equal(value, model.state_dict()[key]), key
    # Sin el bloque codebook no se toca nada.
    assert apply_codebook(reference, config) is None


@pytest.mark.parametrize('problem', ['hash', 'shape', 'tokenizer', 'absolute'])
def test_apply_codebook_rejects_mismatches(config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str) -> None:
    """Hash, forma, tokenizer y ruta absoluta incorrectos fallan antes de entrenar."""
    monkeypatch.chdir(tmp_path)
    shape = (config['modelo']['vocab_size'], config['modelo']['hidden_size'] + (problem == 'shape'))
    path = write_codebook(Path('.'), shape)
    config['modelo']['codebook'] = {'path': str(path.resolve()) if problem == 'absolute' else 'codebook.pt',
                                    'sha256': '0' * 64 if problem == 'hash' else file_sha256(path), 'normalize': 'rows'}
    revision = 'otra' if problem == 'tokenizer' else 'abc123'
    model = construir_modelo(config)
    with pytest.raises(ValueError):
        apply_codebook(model, config, {'tokenizer_id': 'org/modelo', 'tokenizer_revision': revision})


def test_trained_codebook_roundtrip(config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """El embedding exportado de una etapa 1 se carga tal cual y conserva el tokenizer de origen."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('train_codebook', Path('scripts/train_codebook.py').resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    stage = copy.deepcopy(config)
    stage['modelo'].update(method='baseline', freeze_codebook=False)
    stage['salida']['directory'] = 'stage1'
    model = construir_modelo(stage)
    assert model.embedding.weight.requires_grad
    Path('stage1').mkdir()
    metadata = {'tokenizer_id': 'org/tok', 'tokenizer_revision': 'r1'}
    torch.save({'config': stage, 'model': model.state_dict(), 'updates': [3], 'metadata': metadata}, 'stage1/checkpoint.pt')
    path = module.export_trained(stage, 'stage.yaml', Path('codebooks/own.pt'))
    config['modelo']['codebook'] = {'path': str(path), 'normalize': 'none'}
    target = construir_modelo(config)
    apply_codebook(target, config, metadata)
    assert torch.equal(target.embedding.weight, model.embedding.weight)
    with pytest.raises(ValueError):
        apply_codebook(target, config, {'tokenizer_id': 'org/tok', 'tokenizer_revision': 'r2'})


def test_export_completed_epoch_codebook(config: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """La etapa E exporta el último estado solo tras completar su época."""
    import json

    from scripts.train_codebook import export_trained

    stage = copy.deepcopy(config)
    stage['experimento']['prueba'] = 'E'
    stage['modelo'].update(method='baseline', freeze_codebook=False)
    stage['salida']['directory'] = 'stage1'
    stage['datos']['train_stories'] = 3
    model = construir_modelo(stage)
    monkeypatch.chdir(tmp_path)
    Path('stage1').mkdir()
    saved = {'config': stage, 'model': model.state_dict(), 'format': 'full-v1',
             'step': 5, 'updates': [5], 'metadata': {'tokenizer_id': 'org/tok'}}
    torch.save(saved, 'stage1/last.pt')
    report = Path('stage1/report.json')
    output = Path('codebook.pt')
    report.write_text(json.dumps({'completed_steps': False, 'step': 5}))
    with pytest.raises(ValueError, match='completo'):
        export_trained(stage, 'stage1.yaml', output)
    assert not output.exists()
    report.write_text(json.dumps({'completed_steps': True, 'step': 5}))
    export_trained(stage, 'stage1.yaml', output)
    exported = torch.load(output, weights_only=True)
    assert exported['source']['train_stories'] == 3
    assert torch.equal(exported['weight'], model.embedding.weight)
