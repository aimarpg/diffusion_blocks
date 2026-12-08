# DiffusionBlocks sobre una arquitectura SmolLM2-135M

Adaptación experimental de **Shing, Koyama y Akiba, DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation** a una arquitectura de tamaños SmolLM2-135M sobre TinyStories. El objetivo inicial es comprobar entrenamiento por bloques, aprendizaje mínimo y presupuesto de cómputo; todavía no hay una réplica de calidad del paper.

- [Paper](https://arxiv.org/abs/2506.14202)
- [Implementación oficial de referencia, ViT](https://github.com/SakanaAI/DiffusionBlocks)
- [Configuración oficial SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json)
- [W&B](https://wandb.ai/trabajo-integrado/diffusion-blocks)
- Autoría: Aimar Pagonabarraga Gallastegui, Jaime Etxebarria Ugarte.
- Guía del código y del flujo de trabajo: [docs/guia_del_repo.md](docs/guia_del_repo.md).

## Resultados

Experimento F, al final del entrenamiento: 500 prompts del test reservado, juez GPT-2 Large.
Detalle en [reports/generation_benchmark_e](reports/generation_benchmark_e/summary.md).

| Variante | Gen PPL (IC 95%) | MAUVE |
|---|---:|---:|
| Baseline greedy | 4,35 (4,30–4,41) | 0,924 |
| Baseline T=0,70 | 5,96 (5,85–6,07) | 0,948 |
| Baseline T=0,85 | 8,35 (8,11–8,62) | 0,959 |
| Baseline T=1,00 | 19,36 (18,26–20,50) | 0,955 |
| Diffusion split | 5,79 (5,70–5,89) | 0,954 |
| Diffusion full | 5,41 (5,33–5,50) | 0,941 |
| Humano (referencia) | 7,54 (7,40–7,69) | – |

## Instalación

Python 3.11 recomendado. Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Mac Intel, para A/B y tests, usar `pip install -r requirements-macos-intel.txt` en lugar del fichero principal. D, E y F requieren CUDA.

## Datos

A (smoke) no necesita descargas: usa historias de prueba incluidas en el repo. Para
el resto, preparar una vez la caché tokenizada de TinyStories y el tokenizer:

```bash
# Pequeño: 50k historias, para D (~35 s)
python scripts/prepare_data.py --config configs/datos/prepare_d_50k.yaml

# Completo: 1,8 M historias, para F
python scripts/prepare_data.py --config configs/datos/prepare_f_all.yaml
```

E usa su propio subconjunto de 200k historias (`configs/datos/prepare_e_200k.yaml`).
Dataset y tokenizer están fijados a un commit de Hugging Face y cada caché guarda
sus hashes en `manifest.json`.

## Ejecución

Todo entrenamiento se registra en W&B en modo offline (`wandb sync wandb/offline-run-*`
para subirlo). Las salidas van a `runs/`.

```bash
# A: pipeline completo en miniatura, CPU, menos de 5 minutos
python run.py --smoke

# D: aprendizaje en 50k historias (CUDA, ~10 min por variante en RTX 2070)
python run.py --config configs/d/learn_baseline.yaml
python run.py --config configs/d/learn_diffusion_adjusted.yaml

# E: tres variantes de 30 capas sobre 200k historias
python scripts/train_full.py --phase train --budget dataset

# F: TinyStories completo; baseline, codebook propio y difusión por fases
python run.py --config configs/f/baseline_trainable_embeddings.yaml
python scripts/train_codebook.py --config configs/f/codebook_small_ar.yaml --resume
python scripts/train_full.py --config configs/f/suite_sequential.yaml --phase train --budget dataset --resume

# Tests y comprobador de reproducibilidad
pytest tests/ -q
python tools/tiiac_check.py .
```

La [guía de entrenamiento](docs/full_training.md) explica calibración, presupuestos,
reanudación (`--resume`) y el entrenamiento por fases. Método y criterios de las
pruebas iniciales en [docs/pruebas_viabilidad.md](docs/pruebas_viabilidad.md).

## Evaluación

```bash
# E: pérdidas en el test reservado y continuaciones de texto
python scripts/evaluate_full.py --budget dataset --quick

# Benchmark de generación (Gen PPL, MAUVE, diversidad) de D y F
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_d.yaml
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_f.yaml
```

Resultados guardados en [reports/](reports/): comparación de D/E en
[model_comparison](reports/model_comparison/README.md), entrenamiento de F en
[full_dataset_training_comparison.html](reports/full_dataset_training_comparison.html)
y benchmark de F en [generation_benchmark_e](reports/generation_benchmark_e/summary.md).
Guía del benchmark en [docs/benchmark_generacion.md](docs/benchmark_generacion.md).

## Estructura

```text
configs/smoke.yaml, overfit.yaml   Pruebas A y B (CPU)
configs/c/                Piloto C de recursos (T4)
configs/d/                Prueba D (50k historias) y codebook del AR pequeño / SmolLM2
configs/e/                Experimento E (30 capas, 200k historias): variantes, suites y smokes de tests
configs/f/                Experimento F (TinyStories completo): baseline, difusión por fases y codebook
configs/datos/            Preparación de los caches tokenizados de C, D, E y F
configs/evaluacion/       Evaluación de D/E y benchmark de generación de D y F
configs/app/              Demo, publicación de modelos y manifiesto de hashes
src/data/text.py          Tokenización offline y cache de TinyStories
src/models/language.py    Transformer, máscaras, denoisers y sampler
src/models/codebook.py    Carga de codebooks externos congelados
src/models/factory.py     Selección de arquitectura
src/training/probes.py    Pruebas A-D: entrenamiento, evaluación fija y perfilado
src/training/full.py      Experimentos E y F: acumulación, checkpoints reanudables, bloques por fases
src/app/                  Demo de terminal y comparador web (solo cargan checkpoints)
src/utils/                Semillas y seguimiento W&B
scripts/                  Preparar datos, entrenar, evaluar, benchmark, codebooks y modelos publicados
tests/                    Contratos de causalidad, aislamiento y reproducibilidad
docs/                     Diseño y guías de ejecución
run.py                    Entrada única (A-F); demo.py: demo de generación
```

Uso de IA documentado en [AI_USAGE.md](AI_USAGE.md).

## Demo de generación en terminal

Los checkpoints se distribuyen como adjuntos de la release `models-v1`, fuera de
Git. Una vez publicada, descargar un modelo y su tokenizer con:

```bash
python scripts/download_models.py --models e-adjusted
```

Sin `--models` descarga los seis. La [guía de distribución](docs/model_release.md)
explica preparación/publicación y verificación SHA-256. Las
[comparaciones FP32 guardadas](reports/model_comparison/README.md) se incluyen
como informes pequeños, sin pesos ni dataset.

Generar con los checkpoints D/E existentes, sin entrenar ni descargar datos:

```bash
python demo.py                         # elegir modelo y escribir un inicio de historia
python demo.py --list                  # ver modelos disponibles
python demo.py --model d-adjusted e-adjusted --prompt "One day, Lily found a shiny key."
```

La [guía de la demo](docs/demo_cli.md) explica el uso interactivo, la comparación,
las semillas, CPU/GPU y cómo guardar ejemplos. Las rutas y valores por defecto
están en `configs/app/demo.yaml`.

## Comparación de checkpoints en el navegador

```bash
python -m pip install -r requirements-web.txt
python -m src.app.serve
```

Abre la [demo web local](http://127.0.0.1:8000). El comparador descarga al pulsar
**Compare** los checkpoints seleccionados que falten. Más detalles en la [guía web](docs/web_demo.md).
