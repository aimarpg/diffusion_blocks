"""La misma seed tiene que dar el mismo numero. Si este test falla, cualquier
comparacion entre experimentos del proyecto carece de valor."""

from pathlib import Path

import torch
import yaml

from src.models.factory import construir_modelo
from src.training.probes import loss_for
from src.utils.seed import fijar_seed

CFG = yaml.safe_load(Path('configs/smoke.yaml').read_text())
TOKENS = torch.arange(2 * 17).reshape(2, 17) % CFG['modelo']['vocab_size']


def _modelo_y_perdida(seed: int) -> tuple[dict, torch.Tensor]:
    """Construye el modelo real y calcula una pérdida con ruido muestreado."""
    fijar_seed(seed)
    modelo = construir_modelo(CFG)
    loss, _ = loss_for(modelo, TOKENS, torch.ones_like(TOKENS, dtype=torch.bool), 0, CFG)
    return modelo.state_dict(), loss.detach()


def test_la_misma_seed_da_los_mismos_pesos_y_la_misma_perdida():
    pesos_a, loss_a = _modelo_y_perdida(42)
    pesos_b, loss_b = _modelo_y_perdida(42)
    assert pesos_a.keys() == pesos_b.keys()
    assert all(torch.equal(pesos_a[k], pesos_b[k]) for k in pesos_a)
    assert torch.equal(loss_a, loss_b)


def test_seeds_distintas_dan_pesos_distintos():
    pesos_a, loss_a = _modelo_y_perdida(42)
    pesos_b, loss_b = _modelo_y_perdida(1234)
    assert any(not torch.equal(pesos_a[k], pesos_b[k]) for k in pesos_a)
    assert not torch.equal(loss_a, loss_b)
