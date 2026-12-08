"""Serve the local TinyStories checkpoint comparison app."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
import uvicorn
import yaml

from src.app.generate import local_path
from src.app.web_runtime import CheckpointUnavailable, WebRuntime, load_evidence

STATIC = Path(__file__).with_name('static')
LOGGER = logging.getLogger(__name__)


class GenerationRequest(BaseModel):
    """Prompt and settings for one allowlisted checkpoint."""

    model_config = ConfigDict(strict=True, extra='forbid')
    model_id: str
    prompt: str
    seed: int
    max_new_tokens: int


def _read_release(path: str) -> tuple[dict, str]:
    manifest = json.loads(local_path(path).read_text(encoding='utf-8'))
    tag = quote(manifest['tag'], safe='')
    return manifest, f'https://github.com/{manifest["repository"]}/releases/download/{tag}'


def load_config(path: Path) -> tuple[dict, dict]:
    """Load shared inference settings and the web checkpoint catalogue."""
    web = yaml.safe_load(local_path(path).read_text(encoding='utf-8'))
    settings = yaml.safe_load(local_path(web['demo_config']).read_text(encoding='utf-8'))
    if 'release_manifests' in web:
        settings['models'] = {}
    settings['models'].update(web.get('extra_models', {}))
    tokenizer_assets = []
    if tokenizer_path := web.get('tokenizer_manifest'):
        manifest, base_url = _read_release(tokenizer_path)
        tokenizer_assets = [(base_url, asset) for asset in manifest['assets'] if 'model' not in asset]
    for path in web.get('release_manifests', []):
        manifest, base_url = _read_release(path)
        tag = manifest['tag']
        if shared := [asset for asset in manifest['assets'] if 'model' not in asset]:
            tokenizer_assets = [(base_url, asset) for asset in shared]
        for asset in manifest['assets']:
            if 'model' not in asset:
                continue
            alias = asset['model']
            label = asset.get('label', alias)
            model = settings['models'].setdefault(alias, {'label': label, 'description': asset.get('description', label)})
            model.update(checkpoint=asset['path'], group=asset.get('group', tag), release={
                'tag': tag, 'base_url': base_url, 'asset': asset, 'tokenizer_assets': tokenizer_assets,
            })
    return settings, web


def create_app(settings: dict, web: dict) -> FastAPI:
    """Create an app with its own checkpoint runtime and a fixed evidence source."""
    app = FastAPI(title='TinyStories Checkpoint Lab')
    runtime = WebRuntime(settings, web)
    generation = settings['generation']
    app.mount('/static', StaticFiles(directory=STATIC), name='static')

    @app.get('/', include_in_schema=False)
    def index() -> FileResponse:
        """Serve the comparison page."""
        return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})

    @app.get('/api/models')
    def models() -> dict:
        """Return checkpoint availability and shared generation defaults."""
        return {'models': runtime.catalogue(), 'device': str(runtime.device),
                'precision': settings['precision'], 'max_panels': web['max_panels'],
                'max_prompt_chars': web.get('max_prompt_chars'),
                'preferred_models': web.get('preferred_models', []), 'generation': generation}

    @app.post('/api/generate')
    def generate(request: GenerationRequest) -> dict:
        """Generate one result without blocking the HTTP event loop."""
        if request.model_id not in runtime.models:
            raise HTTPException(404, 'Unknown model checkpoint.')
        if not request.prompt.strip():
            raise HTTPException(422, 'Enter a story opening.')
        char_limit = web.get('max_prompt_chars')
        if char_limit is not None and len(request.prompt) > char_limit:
            raise HTTPException(422, f'Use an opening of at most {char_limit} characters.')
        if not 0 <= request.seed < 2**32:
            raise HTTPException(422, 'Seed must be an integer from 0 to 4294967295.')
        if not 1 <= request.max_new_tokens < generation['max_total_tokens']:
            raise HTTPException(422, 'Requested new tokens exceed the generation limit.')
        try:
            return runtime.generate(request.model_id, request.prompt, request.seed, request.max_new_tokens)
        except CheckpointUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except RuntimeError as error:
            LOGGER.warning('Generation failed for %s: %s', request.model_id, error)
            raise HTTPException(503, 'Generation failed for this checkpoint. Check the server log.') from error

    @app.get('/api/evidence')
    def evidence() -> dict:
        """Return the project's saved D/E evaluation metrics and paired generations."""
        source = web.get('evidence_dir')
        if source is None:
            raise HTTPException(404, 'Saved evaluation reports are unavailable.')
        try:
            return load_evidence(local_path(source))
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(503, 'Saved evaluation reports could not be read.') from error

    return app


def main(argv: list[str] | None = None) -> int:
    """Run a single local inference server from the project root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/app/web_demo.yaml'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--port', type=int)
    args = parser.parse_args(argv)
    settings, web = load_config(args.config)
    if args.device:
        settings['device'] = args.device
    uvicorn.run(create_app(settings, web), host=web['host'],
                port=args.port if args.port is not None else web['port'], workers=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
