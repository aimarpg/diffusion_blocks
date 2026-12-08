# DiffusionBlocks sobre una arquitectura SmolLM2-135M

Adaptación experimental de **Shing, Koyama y Akiba, DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation** a una arquitectura de tamaños SmolLM2-135M sobre TinyStories. El objetivo inicial es comprobar entrenamiento por bloques, aprendizaje mínimo y presupuesto de cómputo; todavía no hay una réplica de calidad del paper.

- [Paper](https://arxiv.org/abs/2506.14202)
- [Implementación oficial de referencia, ViT](https://github.com/SakanaAI/DiffusionBlocks)
- [Configuración oficial SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json)
- [W&B](https://wandb.ai/trabajo-integrado/diffusion-blocks)
- Autoría: Aimar Pagonabarraga Gallastegui, Jaime Etxebarria Ugarte.
- Guía del código y del flujo de trabajo: [docs/guia_del_repo.md](docs/guia_del_repo.md).

## Instalación

Python 3.11 recomendado. Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Mac Intel, para A/B y tests, usar `pip install -r requirements-macos-intel.txt` en lugar del fichero principal. C requiere Linux/CUDA y está preparado para T4.

## Pruebas implementadas

La explicación del método, máscaras, criterios de aceptación, limitaciones y ejecución en Colab está en [docs/pruebas_viabilidad.md](docs/pruebas_viabilidad.md).

```bash
# A: pipeline completo reducido, CPU, menos de 5 minutos
python run.py --smoke

# B: aprendizaje mínimo sobre ocho historias repetidas
python run.py --config configs/overfit.yaml

# C: preparar TinyStories y tokenizer, una sola vez y fuera del entrenamiento
python scripts/prepare_data.py --config configs/datos/prepare_c_256.yaml

# C: dos procesos separados, en CUDA/T4
python run.py --config configs/c/pilot_baseline.yaml
python run.py --config configs/c/pilot_diffusion.yaml

# D: aprendizaje y generalización en TinyStories (CUDA, ~10 min por test en RTX 2070)
python scripts/prepare_data.py --config configs/datos/prepare_d_50k.yaml
python run.py --config configs/d/learn_baseline.yaml
python run.py --config configs/d/learn_diffusion_adjusted.yaml  # ruido tuneado

# Comparar recursos de las ejecuciones C
python scripts/compare_pilot.py \
  --baseline runs/prueba_c_baseline/report.json \
  --diffusion runs/prueba_c_diffusion/report.json

pytest tests/ -q
python tools/tiiac_check.py .
```

A/B usan historias de prueba escritas localmente y tokenizer de bytes, sin descargas. C usa el tokenizer oficial y TinyStories con splits oficiales, revisiones resueltas a SHA y hashes del cache tokenizado. No hay importación de pesos oficiales: los modelos se inicializan desde cero.

`run.py` necesita `--smoke` o `--config`; los comandos CPU explícitos son A y B. La configuración de D con el ruido de C (bloques 1-2 con pérdida 0 desde el inicio) se retiró; sigue en el historial de git.

## Artefactos y seguimiento

Cada prueba escribe checkpoint, muestra, pasos e informe JSON en `runs/prueba_*`. La salida es 0 si se cumplen sus criterios y 1 si no. Los errores se propagan y dejan `failure.json` una vez creada la carpeta de salida.

W&B registra todos los entrenamientos en modo offline por defecto. Para sincronizar después: `wandb login` y `wandb sync wandb/offline-run-*`. Los valores de las semillas están en configs y se fijan a través de `src/utils/seed.py`.

## Alcance actual

DiffusionBlocks usa tres bloques de diez capas en C, ruido en embeddings, condicionamiento propio por bloque y una máscara que permite pasado limpio sin revelar el token objetivo. La generación recorre los intervalos mediante Euler.

**Decisión de viabilidad:** el embedding y la proyección de salida están ligados y congelados en ambos pilotos C. Los adaptadores añaden parámetros a diffusion. Los informes distinguen parámetros totales y entrenables. Este prototipo no demuestra aún preentrenamiento completo, calidad competitiva ni viabilidad temporal en T4: C debe ejecutarse allí.

La aplicación web compara los checkpoints entrenados en el proyecto. El fine-tuning de checkpoints oficiales queda pendiente.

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

## Experimento completo: tres variantes, 30 capas

La guía de [entrenamiento completo](docs/full_training.md) documenta preparación,
calibración GPU, entrenamiento reanudable, presupuestos y comparación de calidad.

```bash
python scripts/prepare_data.py --config configs/datos/prepare_e_200k.yaml
python scripts/train_full.py --phase calibrate
python scripts/train_full.py --phase train
python scripts/evaluate_full.py --quick
```

Para una ejecución exploratoria de hasta una hora de entrenamiento por variante,
fuera del presupuesto docente de 20 minutos, usar `--budget extended` tanto al
entrenar como al evaluar. `--all-seeds` repite las tres semillas configuradas;
`--resume` continúa los artefactos de la misma ejecución sin sobrescribirlos.

Para recorrer **todo el dataset de 200k historias** por modelo, sin corte temporal:

```bash
python scripts/train_full.py --phase train --budget dataset
python scripts/evaluate_full.py --budget dataset --quick
```

`budgets.dataset.epochs` configura las pasadas completas (por defecto una).
El preset `extended` sigue limitado a una hora por variante y no garantiza una época.

## Experimento F: TinyStories completo

Una época sobre las 1.799.248 historias únicas de train. El baseline entrena sus
embeddings; la difusión entrena los bloques por fases con un codebook propio,
aprendido antes por un AR de cuatro capas sobre un tercio de las historias.
Detalles en la [guía de entrenamiento](docs/full_training.md#entrenar-los-bloques-de-difusión-por-fases).

```bash
python scripts/prepare_data.py --config configs/datos/prepare_f_all.yaml
python run.py --config configs/f/baseline_trainable_embeddings.yaml
python scripts/train_codebook.py --config configs/f/codebook_small_ar.yaml --resume
python scripts/train_full.py --config configs/f/suite_sequential.yaml --phase train --budget dataset --resume
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_f.yaml
```

Resultados en [reports/full_dataset_training_comparison.html](reports/full_dataset_training_comparison.html)
y [reports/generation_benchmark_e/](reports/generation_benchmark_e/summary.md).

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
