"""Tests de forma: la primera linea de defensa del codigo de ML.

Un fallo de formas no da error: da un modelo que entrena sobre basura. Estos
tests son baratos y detectan la mayoria. Corren sobre el modelo real de
configs/smoke.yaml, en sus dos variantes.
"""

import copy
from pathlib import Path

import pytest
import torch
import yaml

from src.models.factory import construir_modelo
from src.utils.seed import fijar_seed

SMOKE = yaml.safe_load(Path('configs/smoke.yaml').read_text())
VOCAB, DIM = SMOKE['modelo']['vocab_size'], SMOKE['modelo']['hidden_size']
TOKENS = torch.arange(4 * 12).reshape(4, 12) % VOCAB
NOISY = torch.randn(4, 12, DIM, generator=torch.Generator().manual_seed(0))


def _modelo(method: str) -> torch.nn.Module:
    """Modelo smoke con los gates adaLN activos, para que la atención no sea la identidad."""
    cfg = copy.deepcopy(SMOKE)
    cfg['modelo']['method'] = method
    fijar_seed(cfg['experimento']['seed'])
    modelo = construir_modelo(cfg)
    for block in modelo.blocks:
        for layer in block.layers:
            if layer.modulation is not None:
                torch.nn.init.normal_(layer.modulation.weight, std=cfg['modelo']['initializer_range'])
    return modelo


def _salida(modelo: torch.nn.Module, filas: slice) -> torch.Tensor:
    """Logits del baseline, o denoising del bloque 0 con ruido fijo (determinista)."""
    tokens = TOKENS[filas]
    if not modelo.diffusion:
        return modelo(tokens)
    return modelo.denoise(tokens, NOISY[filas], modelo.boundaries[0].expand(len(tokens)), 0)


@pytest.mark.parametrize('method', ['baseline', 'diffusion'])
def test_forward_devuelve_la_forma_esperada(method: str):
    modelo = _modelo(method).eval()
    with torch.no_grad():
        logits = modelo(TOKENS, block=0) if modelo.diffusion else modelo(TOKENS)
    assert logits.shape == (*TOKENS.shape, VOCAB)


@pytest.mark.parametrize('method', ['baseline', 'diffusion'])
def test_el_batch_no_se_mezcla(method: str):
    """Si el modelo mezcla el eje de batch, una fila depende de las demás.
    Es el fallo silencioso mas caro que existe."""
    modelo = _modelo(method).eval()
    with torch.no_grad():
        juntas = _salida(modelo, slice(None))
        sueltas = torch.cat([_salida(modelo, slice(i, i + 1)) for i in range(len(TOKENS))])
    assert torch.allclose(juntas, sueltas, atol=1e-5)


def test_los_gradientes_llegan_a_todos_los_parametros():
    """Un parametro con gradiente None esta desconectado del grafo: existe,
    ocupa memoria y no aprende. En diffusion lo cubre test_only_active_block_updates."""
    modelo = _modelo('baseline')
    modelo(TOKENS).sum().backward()
    sin_gradiente = [n for n, p in modelo.named_parameters()
                     if p.requires_grad and p.grad is None]
    assert not sin_gradiente, f"parametros desconectados: {sin_gradiente}"
