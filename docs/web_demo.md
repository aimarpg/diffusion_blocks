# Compare checkpoints in the browser

Run the following from the repository root in the project Python environment.

```bash
python -m pip install -r requirements.txt -r requirements-web.txt
python scripts/download_models.py --models d-baseline d-adjusted
python -m src.app.serve
```

Open [the local comparison](http://127.0.0.1:8000). Pick a checkpoint in each panel, enter a story opening, and click **Compare**. Each model gets the same text, seed, and requested continuation length. Open **Generation settings** to adjust the length or seed. Each submission starts a fresh continuation.

The downloader restores the selected files and matching tokenizer from the published release. It verifies size and SHA-256 before installing them. Use other D/E aliases with `--models`, or omit the option to restore all six. If the machine already has the files at the configured paths, start the server directly. The full TinyStories baseline appears when its `best.pt` and tokenizer are available locally. [Checkpoint distribution](model_release.md)

## Reading the results

The server keeps one model loaded at a time and generates each continuation in order. **Generation** is the sampler time. **Loading** appears when the server switches or starts cold and includes loading and verifying the checkpoint. Tokens per second counts the tokens the sampler computed. If the model emits EOS, the visible story can end earlier. The model details and comparisons describe story continuation.

**Project results** works with the checked-in D/E reports on a fresh checkout. It shows the recorded quick FP32 metrics and matched story examples with their settings and limitations. Baseline perplexity and diffusion denoising loss describe different objectives. A saved metric appears beneath a live result when the checkpoint hashes match. [Evaluation notes](../reports/model_comparison/README.md)

Configuration is in `configs/web_demo.yaml`, with shared inference settings in `configs/app/demo.yaml`. The app uses CUDA when available and otherwise uses CPU. For explicit CPU use or a different local port:

```bash
python -m src.app.serve --device cpu --port 8001
```

Once the model assets are on disk the app can run offline. The server binds to loopback by default. Keep the model files under their configured relative paths and use one worker to share a single loaded checkpoint.

```bash
python -m pytest tests/test_web_demo.py tests/test_demo.py -q
```
