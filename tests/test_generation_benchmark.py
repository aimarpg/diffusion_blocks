"""Contratos del benchmark de generación y del sampler optimizado."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from src.models.factory import construir_modelo
from src.utils.seed import fijar_seed, seed_temporal


def load_script(name: str):
    """Importa un script de scripts/ como módulo."""
    spec = importlib.util.spec_from_file_location(name, Path(f'scripts/{name}.py').resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config() -> dict:
    """Configuración smoke (CPU) como base."""
    return yaml.safe_load(Path('configs/smoke.yaml').read_text())


def diffusion_model(config: dict) -> torch.nn.Module:
    """Diffusion smoke con gates activos para ejercitar atención entre posiciones."""
    fijar_seed(config['experimento']['seed'])
    model = construir_modelo(config).eval()
    for block in model.blocks:
        for layer in block.layers:
            torch.nn.init.normal_(layer.modulation.weight, std=config['modelo']['initializer_range'])
    return model


def test_denoise_next_matches_full_denoise(config: dict) -> None:
    """Calcular solo la posición objetivo da lo mismo que el denoising completo."""
    model = diffusion_model(config)
    tokens = torch.tensor([[5, 17, 42, 99], [3, 8, 1, 250]])
    noisy = torch.randn(2, 5, config['modelo']['hidden_size'])
    candidate = torch.cat((tokens, torch.zeros_like(tokens[:, :1])), dim=1)
    sigma = torch.tensor([0.5, 0.05])
    for block in range(len(model.blocks)):
        full = model.denoise(candidate, noisy, sigma, block)[:, -1:]
        fast = model.denoise_next(tokens, noisy[:, -1:], sigma, block)
        assert torch.allclose(full, fast, atol=1e-6)


def test_generate_temperature(config: dict) -> None:
    """Muestreo reproducible con seed en baseline; diffusion rechaza temperatura."""
    baseline = copy.deepcopy(config)
    baseline['modelo']['method'] = 'baseline'
    fijar_seed(1)
    model = construir_modelo(baseline).eval()
    prompt = torch.tensor([[1, 2, 3]] * 4)
    with seed_temporal(7):
        first = model.generate(prompt, 6, temperature=1.0)
    with seed_temporal(7):
        second = model.generate(prompt, 6, temperature=1.0)
    assert torch.equal(first, second)
    greedy = model.generate(prompt, 6)
    assert (greedy == greedy[:1]).all()
    with pytest.raises(ValueError):
        diffusion_model(config).generate(prompt, 2, temperature=0.5)


def test_benchmark_metrics() -> None:
    """EOS, entropía, distinct-n, bootstrap y sistemas derivados."""
    bench = load_script('benchmark_generation')
    assert bench.visible([4, 5, 0, 6], 0) == ([4, 5], True)
    assert bench.visible([4, 5], 0) == ([4, 5], False)
    assert bench.unigram_entropy([1, 1, 1]) == 0
    assert bench.unigram_entropy([1, 2]) == pytest.approx(0.6931, abs=1e-4)
    assert bench.distinct([[1, 2, 1, 2]], 2) == pytest.approx(2 / 3)
    table = torch.tensor([[2.0, 1.0], [6.0, 3.0]], dtype=torch.float64)
    assert float(bench.log_ppl(table)) == pytest.approx(2.0)
    index = torch.tensor([[0, 0], [1, 1]])
    assert bench.log_ppl(table, index).tolist() == pytest.approx([2.0, 2.0])
    settings = {'models': {'a': {'baseline': 'x', 'diffusion': 'y'}, 'b': {'baseline': 'z', 'diffusion': 'w'}},
                'baseline_temperatures': [0.0, 1.0]}
    names = [s['name'] for s in bench.system_list(settings)]
    assert names == ['baseline_a_greedy', 'baseline_a_t1', 'diffusion_a', 'baseline_b_greedy', 'baseline_b_t1', 'diffusion_b']
    pairs = bench.comparison_list(bench.system_list(settings))
    assert ('diffusion_a', 'baseline_a_t1') in pairs and ('diffusion_b', 'diffusion_a') in pairs
    # Checkpoints intermedios: diffusion se empareja con el baseline y el diffusion de sus mismas épocas.
    progress = {'models': {'ar': {'baseline': {0.5: 'p', 1: 'q'}}, 'full': {'diffusion': {0.5: 'r', 1: 's'}},
                           'split': {'diffusion': {0.5: 't'}}}, 'baseline_temperatures': [0.0]}
    systems = bench.system_list(progress)
    assert [s['name'] for s in systems] == ['baseline_ar_ep0.5_greedy', 'baseline_ar_ep1_greedy', 'diffusion_full_ep0.5',
                                            'diffusion_full_ep1', 'diffusion_split_ep0.5']
    assert bench.comparison_list(systems) == [('diffusion_full_ep0.5', 'baseline_ar_ep0.5_greedy'),
                                              ('diffusion_full_ep1', 'baseline_ar_ep1_greedy'),
                                              ('diffusion_split_ep0.5', 'baseline_ar_ep0.5_greedy'),
                                              ('diffusion_split_ep0.5', 'diffusion_full_ep0.5')]
    main = [{'prompt_id': 0, 'visible': [1, 2], 'ended': True}, {'prompt_id': 1, 'visible': [3, 4], 'ended': False}]
    extra = [{'prompt_id': 0, 'visible': [1, 2]}]
    metrics = bench.diversity_metrics(main, extra)
    assert metrics['seed_duplicates'] == 1.0 and metrics['eos_rate'] == 0.5

