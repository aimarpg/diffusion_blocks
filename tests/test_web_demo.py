"""Web inference contracts and saved evaluation evidence."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
from threading import Event
from unittest.mock import patch

import pytest
import torch

pytest.importorskip('fastapi')
pytest.importorskip('httpx')
from fastapi.testclient import TestClient

from src.app import serve
from src.app.generate import CheckpointGenerator
from test_demo import demo_files  # noqa: F401


@pytest.fixture
def client(demo_files: tuple[dict, dict]) -> TestClient:
    """Serve two tiny checkpoints using the real generation path."""
    _, settings = demo_files
    for model in settings['models'].values():
        model['tokenizer_path'] = None
    return TestClient(serve.create_app(settings, {'max_panels': 3}))


def test_api_matches_generator(client: TestClient, demo_files: tuple[dict, dict]) -> None:
    """Both API results match direct inference, with reusable checkpoints."""
    _, settings = demo_files
    catalogue = client.get('/api/models').json()
    assert all(model['available'] for model in catalogue['models'])
    prompt = 'Once upon a time'
    for name in ('baseline', 'diffusion'):
        request = dict(model_id=name, prompt=prompt, seed=456, max_new_tokens=4)
        expected = CheckpointGenerator(Path(f'{name}.pt'), settings, torch.device('cpu')).generate(prompt, 456, 4)
        response = client.post('/api/generate', json=request)
        assert response.status_code == 200
        assert response.json()['token_ids'] == expected['token_ids']
        assert response.json()['checkpoint_sha256'] == expected['checkpoint_sha256']
        assert response.json()['load_seconds'] is not None
        assert client.post('/api/generate', json=request).json()['load_seconds'] is None


def test_bad_requests_and_broken_checkpoint(client: TestClient) -> None:
    """Invalid or broken checkpoints leave later requests usable."""
    request = dict(model_id='baseline', prompt='Once', seed=456, max_new_tokens=4)
    for overrides, code in [({'model_id': '../baseline.pt'}, 404), ({'prompt': '   '}, 422),
                            ({'prompt': 'a' * 300}, 422), ({'seed': -1}, 422),
                            ({'seed': '456'}, 422), ({'extra': True}, 422)]:
        assert client.post('/api/generate', json={**request, **overrides}).status_code == code
    Path('diffusion.pt').unlink()
    assert client.post('/api/generate', json={**request, 'model_id': 'diffusion'}).status_code == 503
    Path('diffusion.pt').touch()
    with patch('src.app.web_runtime.CheckpointGenerator', side_effect=pickle.UnpicklingError):
        assert client.post('/api/generate', json={**request, 'model_id': 'diffusion'}).status_code == 503
    with patch('src.app.web_runtime.CheckpointGenerator', side_effect=ValueError('tokenizer mismatch')):
        assert client.post('/api/generate', json={**request, 'model_id': 'diffusion'}).status_code == 503
    assert client.post('/api/generate', json=request).status_code == 200


def test_serializes_generation_across_requests(client: TestClient) -> None:
    """A second request cannot enter the seeded generator while another runs."""
    entered, finish, second_entered = Event(), Event(), Event()
    generate = CheckpointGenerator.generate

    def blocking_generate(self, prompt, seed, max_new_tokens):
        if prompt == 'First':
            entered.set()
            assert finish.wait(5)
        else:
            second_entered.set()
        return generate(self, prompt, seed, max_new_tokens)

    def send(prompt):
        return client.post('/api/generate', json=dict(
            model_id='baseline', prompt=prompt, seed=456, max_new_tokens=4))

    with patch.object(CheckpointGenerator, 'generate', blocking_generate), ThreadPoolExecutor(2) as pool:
        first = pool.submit(send, 'First')
        try:
            assert entered.wait(5)
            second = pool.submit(send, 'Second')
            assert not second_entered.wait(0.2)
        finally:
            finish.set()
        assert first.result().status_code == second.result().status_code == 200
        assert second_entered.is_set()


def test_page_and_saved_reports() -> None:
    """The evidence and frontend are available without any registered models."""
    settings, web = serve.load_config(Path('configs/web_demo.yaml'))
    settings['models'] = {}
    app = serve.create_app(settings, web)
    with TestClient(app) as client:
        assert 'Compare checkpoints' in client.get('/').text
        assert client.get('/static/compare.js').status_code == 200
        assert client.get('/api/models').json()['models'] == []
        evidence = client.get('/api/evidence').json()
    assert len(evidence['examples']) == 10
    assert len(evidence['metrics']) == 6
    assert {row['metric'] for row in evidence['metrics']} == {'next_token_ce', 'loss_sigma_max'}
    assert all(len(row['sha256']) == 64 for row in evidence['metrics'])
