# Checkpoint comparison web app implementation plan

## Goal

Build a local browser demo that sends one TinyStories opening to several saved checkpoints and shows the continuations side by side. The page uses a chat-style layout, with an independent model selector in each panel. Each submission starts a fresh story continuation. The demo also gives the audience access to the project's recorded D/E results.

## Design and scope

Use FastAPI with a small HTML, CSS and JavaScript frontend served from the same Python process. The comparison layout and per-panel states stay in the frontend. The server validates inputs, resolves checkpoint aliases and calls the existing `CheckpointGenerator`. FastAPI can serve the frontend assets directly. [FastAPI static files](https://fastapi.tiangolo.com/tutorial/static-files/)

Gradio Blocks is an alternative if the priority changes to a quick Python-only demo. FastAPI with plain frontend files gives the project direct control over the side-by-side layout, narrow-screen tabs, and how each result arrives. The first release is a single-process demo on the machine that holds the models. A public deployment, token-by-token streaming and persistent sessions are separate decisions.

### Browser experience

- Start with two model panels when two live models are available. Let the user add or remove panels and pick a checkpoint in each. Three slots by default cover the baseline and both diffusion variants. Keep the same panels visible as tabs on narrow screens.
- Put one shared story-opening field and one **Compare** button above the results. Send the exact same prompt, seed and requested token count to every panel. Put seed and output length under generation settings, with defaults taken from `configs/app/demo.yaml`.
- Show results as each checkpoint finishes. Each panel shows the checkpoint label, method, its continuation, generation time, tokens per second and an indication if EOS ended the visible text. Show checkpoint loading time separately when a load occurs. Label tokens per second by the tokens the sampler actually computed, since the text can end at an earlier EOS.
- Keep current results in the browser tab. Lock comparison controls during a run so a result cannot land under a different model label. A failed panel displays its own error and the remaining panels continue.
- Add a **Project results** view for the saved D/E reports and matched story examples. Show which checkpoints and evaluation settings produced them. Use the same view to present existing work when live checkpoint files are missing.

## File layout

| Path | Responsibility |
| --- | --- |
| `src/app/serve.py` | Replace the placeholder with the server entry point, request validation, API routes and static file mounting. |
| `src/app/web_runtime.py` | Load server configuration, resolve aliases, report availability and manage one active `CheckpointGenerator`. |
| `src/app/generate.py` | Reuse the existing generator and its checkpoint, tokenizer, sampler, precision and seed behavior. [Existing implementation](../../../src/app/generate.py) |
| `src/app/static/index.html` | Shared prompt, checkpoint panels and project results view. |
| `src/app/static/styles.css` | Comparison grid, narrow-screen tabs, accessible controls and result states. |
| `src/app/static/compare.js` | Panel selection, a snapshot of the submitted prompt and settings, sequential requests and result rendering. |
| `configs/app/web_demo.yaml` | Reference `configs/app/demo.yaml` for the six D/E models and inference defaults. Add web settings and the optional full TinyStories baseline with its checkpoint and tokenizer paths. |
| `requirements-web.txt` | Pin the web server and API test dependencies separately from the training dependencies. |
| `tests/test_web_demo.py` | Cover the HTTP contract, instance reuse, failure recovery and parity with fixture checkpoint inference. |
| `docs/web_demo.md` and `README.md` | Document launch, asset restoration and the meaning of the displayed metrics. |

Run the app from the repository root with `python -m src.app.serve --config configs/app/web_demo.yaml`. Default to loopback and use the existing automatic CPU/CUDA selection, with a device override for verification. Keep paths relative and all app code independent of `src/training/`. Use `src/utils/seed.py` through the existing generator. Keep inference defaults and web limits in YAML. Checkpoint binaries remain in `runs/` and tokenizers in `data/`.

## API and inference flow

| Route | Request and response |
| --- | --- |
| `GET /` | Serve the comparison page and its local assets. |
| `GET /api/models` | Return aliases, display metadata, availability and shared generation defaults. Check file presence without loading any weights. Report missing tokenizer assets and leave full hash validation to the loader. |
| `POST /api/generate` | Accept `model_id`, `prompt`, `seed` and `max_new_tokens`. Return the alias, checkpoint hash, continuation, generated token IDs, EOS position, device, precision, generation seconds, tokens per second and checkpoint load time when applicable. Return a clear error for an unknown alias, unavailable assets, invalid settings or a prompt that exceeds the token budget. |
| `GET /api/evidence` | Return a fixed subset of the checked-in D/E reports with their settings, checkpoint hashes and matched examples. Read from configured, server-owned paths. |

The browser sends one request per selected panel and fills panels in order. Other browser tabs can submit their own comparisons. The server serializes both loading and generation, including across tabs, because `seed_temporal` temporarily changes process-wide RNG state and multiple checkpoints can exhaust GPU memory. Keep the current generator loaded while the same alias is reused. Release it before switching checkpoints, and cache the replacement only after it loads successfully. Run blocking inference outside the HTTP event loop. Browser requests use server-owned aliases for checkpoints and tokenizers. [FastAPI concurrency](https://fastapi.tiangolo.com/async/) · [Seed utilities](../../../src/utils/seed.py)

For live comparisons, use the same device, FP32 settings and generation budget. Each checkpoint retains its configured noise schedule. Saved D/E results are preliminary measurements under their recorded conditions. Display baseline cross-entropy and perplexity alongside the separately labeled diffusion `loss_sigma_max` diagnostic. Any saved metric shown for a live result must match that result's checkpoint SHA-256. The full TinyStories baseline has validation evidence in its training report and a held-out evaluation is pending. [D/E evaluation notes](../../../reports/model_comparison/README.md) · [Project status](../../../AGENTS.md)

## Implementation order

1. **Wire up one checkpoint.** Add the web config and routes for the catalogue and generation. Use a fixture checkpoint to verify that the API produces the same token IDs as direct inference with the same prompt and seed. Test missing and unknown aliases, blank and overlong prompts, and an empty continuation caused by immediate EOS. Preserve the existing CLI tests.
2. **Make checkpoint switching safe.** Put lazy loading and generation behind one server-side lock. Verify that concurrent requests cannot interleave the seeded sections, that the active model is reused, and that a failed checkpoint load allows a later valid request to succeed. Wire up the full TinyStories baseline with its local tokenizer configuration. Keep it outside `configs/app/demo.yaml` so the six-model release inventory stays intact.
3. **Build the comparison UI.** Add the shared composer, model panels, narrow-screen tabs and per-panel progress. Check that the exact inputs reach every selected checkpoint and that results remain associated with the submitted checkpoint even if a panel fails. Show missing-model information on startup and support generation with just one model available.
4. **Present existing project evidence.** Read the checked-in report data, display matched continuations and preserve the original metric names and caveats. Verify that the evidence view works without any model files and that live result annotations only appear for matching checkpoint hashes.
5. **Verify the live demo and document it.** Run the web and existing CLI tests, then a short real-checkpoint comparison on an available CPU or CUDA machine. Use one autoregressive and one diffusion checkpoint, compare their token IDs with the CLI on the same device and settings, repeat once, and exercise the desktop and narrow-screen layouts. Record device and precision, show generation and loading time separately, and verify that the server starts without the training dataset or W&B.

## Asset readiness

The current checkout has `runs/full_baseline_tinystories_all_trainable_embeddings/best.pt` and the tokenizer under `data/tinystories_all_tokens/tokenizer`. Its five tokenizer files match the hashes in the D/E release manifest. Checkpoint compatibility through the generation loader is still part of implementation verification. The six catalogue D/E checkpoints and their configured `data/full_tokens/tokenizer` directory are absent from this checkout.

For the first two-model live demo, provision `e-baseline` and `e-adjusted` with `python scripts/download_models.py --models e-baseline e-adjusted` if the release is accessible, or copy the files and original tokenizer from the training workspace. The saved examples are already available under `reports/model_comparison/`. [Model distribution guide](../../../docs/model_release.md)
