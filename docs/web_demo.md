# Compare checkpoints in the browser

Run the following from the repository root in the project Python environment.

```bash
python -m pip install -r requirements.txt -r requirements-web.txt
python -m src.app.serve
```

Open [the local comparison](http://127.0.0.1:8000). Pick a checkpoint in each panel, enter a story opening, and click **Compare**. Each model gets the same text, seed, and requested continuation length. Open **Generation settings** to adjust the length or seed. Each submission starts a fresh continuation.

The picker includes twelve complete checkpoints from `models-v2`, grouped by training approach. Select up to three models. On **Compare**, the server reuses matching local checkpoints and downloads missing selections and their tokenizer as needed. The page shows download progress, and the server verifies size and SHA-256 before installing files in `runs/web_model_cache` for later comparisons. The first run of a large checkpoint may take time. [Full TinyStories model release](https://github.com/aimarpg/diffusion_blocks/releases/tag/models-v2)

## Reading the results

The server keeps one model loaded at a time and generates each continuation in order. **Generation** is the sampler time. **Loading** appears when the server switches or starts cold and includes loading and verifying the checkpoint. The charts share a scale and show how many tokens the sampler computed per second during generation. If the model emits EOS, the visible story can end earlier.

**Project results** shows matched story examples from the checked-in D/E reports on a fresh checkout. A saved metric appears beneath a live result when the checkpoint hashes match. [Evaluation notes](../reports/model_comparison/README.md)

Configuration is in `configs/app/web_demo.yaml`, with shared inference settings in `configs/app/demo.yaml`. The app uses CUDA when available and otherwise uses CPU. For explicit CPU use or a different local port:

```bash
python -m src.app.serve --device cpu --port 8001
```

Once the model assets are on disk the app can run offline. The server binds to loopback by default. Keep the model files under their configured relative paths and use one worker to share a single loaded checkpoint.

```bash
python -m pytest tests/test_web_demo.py tests/test_demo.py -q
```
