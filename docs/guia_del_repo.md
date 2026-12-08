# Guía del repositorio

Esta guía explica cómo está organizado el código, qué hace cada fichero y cada
función, y en qué orden se usan. Para los resultados y las decisiones de diseño
de cada prueba, ver [pruebas_viabilidad.md](pruebas_viabilidad.md) y
[full_training.md](full_training.md).

## 1. La idea en un párrafo

Hay dos modelos que comparten arquitectura (un Transformer tipo SmolLM2: RMSNorm,
atención GQA con RoPE y MLP SwiGLU):

- **Baseline**: un modelo de lenguaje autoregresivo normal. Todas las capas forman
  un solo bloque y se entrenan juntas con backprop prediciendo el siguiente token.
- **Diffusion (DiffusionBlocks)**: las capas se parten en 3 bloques independientes.
  Cada bloque es un *denoiser* que aprende a limpiar el embedding del token actual
  cuando está contaminado con ruido de un rango concreto de σ (el bloque 0, el
  ruido más fuerte; el bloque 2, el más débil). Los bloques no comparten
  gradientes: cada uno tiene su propio optimizador y en cada paso se entrena solo
  uno. Para generar, se parte de ruido puro y se pasa por los tres bloques en
  orden, reduciendo σ hasta obtener un embedding que se traduce a token.

Para que los bloques sean de verdad independientes, la tabla de embeddings (el
**codebook**) está congelada: si se entrenara, todos los bloques la modificarían
a la vez.

## 2. Mapa de dependencias

```text
                      configs/*.yaml  (todos los hiperparámetros)
                             │
 scripts/prepare_data.py ──► data/<cache>/  (ids tokenizados + tokenizer + manifest.json)
                             │
                     src/data/text.py: load_text()  ──► DataLoaders
                             │
 src/models/factory.py ──► src/models/language.py: LanguageModel
          ▲                  ▲
          │                  └── src/models/codebook.py (codebook externo opcional)
          │
 run.py ──┬──► src/training/probes.py: run_probe()   pruebas A, B, C, D
          └──► src/training/full.py:   run_full()    experimento E
                      │  (usa loss_for/evaluate de probes.py)
                      ▼
                runs/<nombre>/  (checkpoint, report.json, steps.jsonl…)
                      │
       ┌──────────────┼───────────────────────┐
 scripts/evaluate_full.py   scripts/benchmark_generation.py   demo.py → src/app/
```

`src/utils/seed.py` (semillas) y `src/utils/tracking.py` (W&B) los usan todos.
`src/app/` no importa nada de `src/training/`: solo carga un checkpoint y genera.

## 3. Flujo de trabajo de principio a fin

### 3.1 Preparar datos (una vez por tamaño)

```bash
python scripts/prepare_data.py --config configs/datos/prepare_e_200k.yaml
```

| Config | Salida | Historias train / validation / test | Usado por |
|---|---|---|---|
| `datos/prepare_c_256.yaml` | `data/pilot_tokens` | 256 / 32 / – | C |
| `datos/prepare_d_50k.yaml` | `data/learn_tokens` | 50 000 / 500 / – | D |
| `datos/prepare_e_200k.yaml` | `data/full_tokens` | 200 000 / 2 000 / 2 000 | E, evaluación, demo |

A y B no necesitan este paso: usan `tests/fixtures/stories.jsonl` con un
tokenizer de bytes, sin conexión a internet.

### 3.2 Entrenar

Todo entra por `run.py`, que lee el YAML y mira `experimento.prueba`:

```bash
python run.py --smoke                                  # A  (configs/smoke.yaml)
python run.py --config configs/overfit.yaml            # B
python run.py --config configs/d/learn_baseline.yaml   # C o D → run_probe
python run.py --config configs/e/baseline.yaml    # E → run_full
```

Para E es más cómodo `scripts/train_full.py`, que lanza las tres variantes
(baseline, diffusion con ruido original y diffusion con ruido ajustado) en serie
y aplica el presupuesto elegido:

```bash
python scripts/train_full.py --phase verify      # 6 pasos con la fixture: ¿funciona?
python scripts/train_full.py --phase calibrate   # 42 pasos en GPU: tiempo y memoria
python scripts/train_full.py --phase train --budget dataset   # una época completa
```

### 3.3 Evaluar

```bash
python scripts/evaluate_full.py --budget dataset --quick   # CE en test + continuaciones
python scripts/benchmark_generation.py                     # Gen PPL, MAUVE, diversidad (D)
```

### 3.4 Usar los modelos

```bash
python scripts/download_models.py --models e-adjusted   # descarga de la release de GitHub
python demo.py
```

### 3.5 Las pruebas A–E, en orden histórico

| Prueba | Pregunta | Datos | Capas | Dónde |
|---|---|---|---|---|
| A | ¿El pipeline completo corre en < 5 min en CPU? | fixture | 6 | `configs/smoke.yaml` |
| B | ¿Cada bloque puede memorizar 8 historias? | fixture | 6 | `configs/overfit.yaml` |
| C | ¿Cuánto tarda y cuánta memoria usa el tamaño real en una T4? | 256 historias | 30 | `configs/c/` |
| D | ¿Aprende y generaliza a historias nuevas? ¿Qué codebook conviene? | 50k | 12 | `configs/d/` |
| E | Entrenamiento completo de las tres variantes | 200k | 30 | `configs/e/` |

## 4. Las configuraciones

Cada YAML de entrenamiento tiene las mismas secciones. Ningún hiperparámetro está
escrito en el código.

| Sección | Qué contiene |
|---|---|
| `experimento` | `nombre` (carpeta y run de W&B), `prueba` (A–E) y `seed` |
| `modelo` | arquitectura (`hidden_size`, capas, cabezas…), `method` (baseline/diffusion), `num_blocks`, `freeze_codebook`, `noise` y, opcionalmente, `codebook` |
| `modelo.noise` | rango de σ (`min`, `max`), distribución log-normal (`log_mean`, `log_std`), `sigma_data`, `logit_temperature`, `steps_per_block` y `clamp` para generar |
| `datos` | `source` (fixture/cache), `path`, longitud de secuencia, batch, número de historias |
| `entrenamiento` | dispositivo, precisión, LR, AdamW, recorte de gradiente, pasos, límite de tiempo; en E también acumulación, warmup/coseno, `epochs`, `block_schedule` y `block_data` |
| `evaluacion` | seed fija de evaluación, número de batches, cada cuánto validar |
| `generacion` | prompt y longitud de la muestra (solo probes) |
| `presupuesto` | tiempo total permitido (regla 5/20) |
| `salida` | carpeta en `runs/` |
| `wandb` | proyecto, entidad, `modo` (offline por defecto) |

Otros YAML que no son de entrenamiento: `configs/datos/` (preparación de datos),
`configs/evaluacion/` (evaluación y benchmark), `configs/app/` (demo y release),
`configs/e/suite.yaml` y `configs/f/suite_sequential.yaml` (suites: qué configs,
qué seeds y qué presupuestos), `configs/e/batch_calibration.yaml` y
`configs/d/codebook_*.yaml` (codebooks).

## 5. Fichero por fichero

### `run.py`

- `cargar_config(ruta)`: lee un YAML.
- `main()`: con `--smoke` usa `configs/smoke.yaml`. Si `prueba == 'E'` llama a
  `run_full` (que admite `--resume`); si no, a `run_probe`. Devuelve 1 si la prueba
  no pasa su criterio.

### `src/data/text.py`: datos

- `TextTokenizer`: protocolo (`encode`/`decode`) que cumplen los dos tokenizers.
- `ByteTokenizer`: cada byte UTF-8 es un token (ID = byte + 2; 0 es padding y 1 es EOS).
  Solo para A/B y los tests.
- `windows(stories, length, pad)`: corta **cada historia por separado** en ventanas
  de `length + 1` tokens (el token extra es la etiqueta del último). Una ventana
  nunca mezcla dos historias. Devuelve los tokens con padding y una máscara
  `valid` que marca los tokens reales.
- `load_text(cfg, validation_split)`: carga la fixture o el cache. Con el cache,
  comprueba el SHA-256 del tokenizer y de cada split contra `manifest.json`, y que
  el vocabulario coincida con el modelo. Devuelve los loaders de train y validación
  (o test, si `validation_split='test'`), el tokenizer y los metadatos.

### `scripts/prepare_data.py`: crear el cache

- `prepare(cfg)`: fija la revisión del dataset y del tokenizer a un SHA de
  Hugging Face, descarga en streaming las primeras N historias **únicas** de los
  splits oficiales (quita duplicados también entre splits), las tokeniza con EOS
  al final y escribe `train.json`, `validation.json`, `test.json` (el test es la
  continuación de validation que no se usa para validar), el tokenizer y el
  `manifest.json` con todos los hashes. No sobrescribe un cache existente.

### `src/models/language.py`: el modelo

- `RMSNorm`: normalización por la raíz de la media de los cuadrados, calculada en float32.
- `attention_mask(length, diffusion)`: en el baseline es causal. En diffusion la
  secuencia tiene longitud `2L`: primero los `L` embeddings limpios y después los
  `L` ruidosos. La parte limpia es causal. La posición ruidosa *i* ve los tokens
  limpios anteriores a *i* y a sí misma, pero **no** el token limpio *i* (sería
  hacer trampa) ni otras posiciones ruidosas.
- `Layer`: una capa Transformer (atención GQA con RoPE y MLP SwiGLU). En diffusion,
  `modulation` produce desplazamiento, escala y gate a partir de σ (estilo adaLN de
  DiT), inicializados a cero para que la capa empiece como una capa normal.
  - `_rope`: aplica la rotación RoPE a q y k.
- `Block`: grupo de capas + RMSNorm final. En diffusion convierte log σ en un
  vector de condicionamiento (senos y cosenos seguidos de un MLP).
- `LanguageModel`:
  - `__init__`: valida la config, crea el embedding (inicializado **antes** que el
    resto para que baseline y diffusion tengan el mismo codebook con la misma
    seed), crea 1 bloque (baseline) o `num_blocks` (diffusion), congela el
    embedding y calcula `boundaries`: los σ que separan los bloques, elegidos para
    que cada bloque reciba la misma probabilidad bajo la log-normal truncada.
  - `sample_sigma(block, batch)`: muestrea σ dentro del intervalo de un bloque.
  - `denoise(tokens, noisy, sigma, block)`: ejecuta un bloque con el
    precondicionamiento de EDM: `salida = c_skip·ruidoso + c_out·F(x)`.
  - `denoise_next(...)`: igual que `denoise` pero solo para la última posición.
    Se usa al generar y es unas 2,5 veces más rápido.
  - `forward(tokens, block, sigma, noise)`: en el baseline devuelve los logits del
    siguiente token. En diffusion añade ruido `σ·ε` al embedding de cada token,
    lo limpia con el bloque indicado y devuelve logits = `predicción · Eᵀ / logit_temperature`
    (cuánto se parece a cada embedding del vocabulario).
  - `_clamp(prediction)`: sustituye la predicción por el embedding del token más
    cercano (Diffusion-LM). Sin esto la generación se queda entre tokens y produce ruido.
  - `generate(prompt, count, temperature)`: genera token a token. Baseline: argmax
    o muestreo con temperatura. Diffusion: parte de `ε·σ_max`, hace
    `steps_per_block` pasos de Euler en el intervalo de cada bloque, hace una
    última predicción en σ_min y toma el argmax.

### `src/models/factory.py`

- `construir_modelo(cfg)`: punto único para crear el modelo a partir de
  `cfg['modelo']`. `nombre: language` crea `LanguageModel`; cualquier otro
  nombre da error.

### `src/models/codebook.py`: codebook externo (opcional)

- `file_sha256(path)`: hash de un fichero.
- `prepare_codebook(weight, settings, sigma_data)`: centra y reescala el codebook
  para que su escala encaje con `sigma_data`. Con `rows`, cada fila tiene norma
  √d·σ_data; con `global`, toda la matriz tiene RMS σ_data.
- `apply_codebook(model, cfg, metadata)`: si la config tiene `modelo.codebook`,
  carga el fichero, comprueba hash, forma y que procede del mismo tokenizer que
  los datos, y lo copia al embedding. Se aplica después de construir el modelo,
  así que el resto de la inicialización no cambia.

Los codebooks se crean con:

- `scripts/export_codebook.py`: `export(cfg)` extrae los embeddings de SmolLM2-135M
  de Hugging Face (con la revisión fijada).
- `scripts/train_codebook.py`: entrena un baseline pequeño con embedding libre
  (`run_probe`) y `export_trained()` guarda su embedding como codebook propio.

### `src/training/probes.py`: pruebas A–D

- `loss_for(model, tokens, valid, block, cfg, sigma)`: la pérdida de un batch.
  Baseline: entrada `tokens[:-1]` y etiquetas `tokens[1:]` (siguiente token).
  Diffusion: entrada y etiqueta son el mismo token (hay que recuperarlo de su
  versión ruidosa). El padding se ignora. Devuelve la pérdida y el número de tokens.
- `evaluate(model, loader, cfg, device, blocks)`: pérdida media de cada bloque
  (`loss_block_k`) con una seed de evaluación fija, de modo que el ruido es el
  mismo en todas las evaluaciones, y sin alterar el RNG del entrenamiento. En
  diffusion añade `loss_sigma_max`: el bloque 0 en el σ máximo, donde el token
  apenas se ve. Es lo más parecido a la CE de siguiente token del baseline (algo
  optimista). En el baseline añade `perplexity`.
- `_sync(device)`: espera a la GPU para que los tiempos sean reales.
- `run_probe(cfg)`, en orden:
  1. Valida la config (C exige CUDA, FP16 exige CUDA…).
  2. Carga los datos, construye el modelo y aplica el codebook.
  3. Crea un AdamW **por bloque** (baseline: uno solo).
  4. Evalúa antes de entrenar.
  5. Bucle: en el paso *s* entrena el bloque `s % nº_bloques` (round-robin), con
     FP16 + GradScaler si procede y recorte de gradiente. Registra cada paso en W&B
     y en `steps.jsonl`, y valida cada `eval_every` pasos.
  6. Evalúa después, guarda `checkpoint.pt`, lo recarga y comprueba que los pesos
     son idénticos (en A/B, también que genera lo mismo).
  7. Genera una muestra y escribe `report.json` con métricas, tiempos, memoria y
     `passed`.

  Criterio `passed`: todos los bloques se actualizaron, el checkpoint se recarga
  igual y no se superó el presupuesto. B y D además exigen que baje la pérdida de
  cada bloque (B en train, D en validación). C exige suficientes pasos medidos y
  ninguno omitido. Si algo falla, escribe `failure.json`.

### `src/training/full.py`: experimento E

Es `run_probe` con lo necesario para entrenamientos largos: acumulación de
gradiente, scheduler de LR, checkpoints de los que se puede reanudar exactamente
y entrenamiento de bloques por fases.

- `relative_path(value)`: rechaza rutas absolutas o con `..`.
- `BatchStream`: sustituye al DataLoader de train. Recorre una permutación
  aleatoria por época con un generador propio. Como guarda `order`, `position`,
  `epoch` y el estado del generador (`state_dict`), al reanudar continúa en el
  mismo batch exacto. `next()` devuelve un microbatch y `skip()` lo salta sin
  materializarlo.
- `take_update(stream, accumulation, epoch_mode)`: los microbatches de una
  actualización. En modo época no cruza el final de la época, así que el último
  batch puede ser más pequeño y no se repiten datos.
- `block_plan(tcfg, blocks, steps_per_epoch, epochs)`: decide cómo se reparten
  las actualizaciones entre bloques:
  - `interleaved/split` (por defecto): actualización *k* → bloque `k % 3`, como en las probes.
  - `sequential/split`: los mismos datos para cada bloque, pero primero todo el
    bloque 0, después el 1 y después el 2. Solo el bloque activo está en la GPU.
  - `sequential/full`: cada bloque ve la época entera (3 veces más actualizaciones).
- `learning_rate(cfg, update, total)`: warmup lineal y después coseno hasta
  `min_lr_ratio`. Cuenta las actualizaciones **del bloque activo**, no las globales.
- `save_checkpoint(path, state)`: escribe en `.tmp` y renombra, para que un corte
  a mitad no deje un checkpoint corrupto.
- `resume_signature(cfg)`: la parte de la config que debe coincidir para reanudar.
  Se puede cambiar el tiempo disponible y W&B, pero nada más.
- `run_full(cfg, resume, stop_after)`, en orden:
  1. Validaciones, y si se reanuda, comprobar que la config, el cache, la versión
     de PyTorch y la GPU coinciden con el checkpoint.
  2. Carga datos y modelo, crea un AdamW por bloque, el GradScaler y el `BatchStream`.
  3. Si reanuda, restaura modelo, optimizadores, scaler, stream, RNG y contadores,
     y recorta `steps.jsonl` al último paso guardado.
  4. Funciones internas: `place` (en modo sequential, mueve a la GPU solo el bloque
     activo y su AdamW), `checkpoint`/`best_checkpoint` (el estado completo) y
     `validate` (evalúa y guarda `best.pt` si mejora: `loss_sigma_max` en diffusion,
     `loss` en baseline; en sequential, el mejor estado de cada bloque por separado).
  5. Bucle principal: elige el bloque, fija el LR, toma los microbatches, suma
     pérdidas ponderadas por número de tokens, recorta el gradiente y da el paso.
     Escribe `steps.jsonl`, registra en W&B, valida cada `eval_every` y guarda
     `last.pt` cada `checkpoint_every`. Al acabar una fase sequential, valida y
     pasa al siguiente bloque con un stream nuevo.
  6. Validación final, `last.pt`, `best.pt` y `report.json` (pasos, épocas,
     tokens/s, memoria pico, bloques inactivos, si se cumplió el presupuesto).

`stop_after` solo lo usan los tests: corta el entrenamiento para comprobar que
reanudar da exactamente lo mismo que no cortar.

### `src/utils/seed.py`: semillas (único sitio donde se fijan)

- `fijar_seed(seed)`: fija Python, NumPy, PyTorch y CUDA, y pone cuDNN en modo determinista.
- `seed_temporal(seed)`: context manager. Fija una seed dentro del bloque y al salir
  restaura el estado anterior. Se usa en evaluación y generación para que no
  alteren el RNG del entrenamiento.
- `capturar_rng()` / `restaurar_rng(state)`: guardan y restauran todo el RNG en
  el checkpoint (reanudación exacta).
- `generador_datos(seed)`: generador independiente para el orden de los datos.

### `src/utils/tracking.py`: W&B

- `abrir_run(cfg)`: abre el run, o devuelve `None` si `wandb.modo: disabled` (tests).
- `registrar(run, métricas, paso)`: registra si hay run abierto.

### Evaluación y benchmarks (`scripts/`)

- `evaluate_full.py`
  - `run_evaluation(settings, resume)`: comprueba que todos los checkpoints usan
    los mismos datos y arquitectura, calcula `evaluate` sobre el **test** y genera
    continuaciones de los mismos prompts (los primeros 16 tokens de historias de
    test) con las mismas seeds. Escribe `summary.json`, `generations.jsonl` y una
    plantilla de evaluación ciega (`blind_ratings.csv` + `blind_key.json`). Con
    `--resume` reutiliza las generaciones ya hechas.
  - `repetition(ids, n)`: fracción de n-gramas repetidos.
  - `validate_external_test_cache(...)`: si se evalúa con otro cache, comprueba que
    el tokenizer es el mismo y que el test no contiene historias de train.
  - `main()`: `--budget`/`--all-seeds` deducen los checkpoints de la suite E;
    `--quick` reduce a 10 prompts y 48 tokens.
- `benchmark_generation.py`: calidad automática de generación sobre 500 prompts.
  `system_list` combina checkpoints y temperaturas, `generate_rows` genera,
  `judge_pass` puntúa con GPT-2 Large (Gen PPL), y MAUVE, `distinct`,
  `unigram_entropy` y `diversity_metrics` miden la diversidad. `write_reports` y
  `plot_frontier` producen `summary.md` y la gráfica calidad/diversidad.
- `compare_pilot.py`: `compare()` calcula los ratios de tiempo y memoria entre los
  informes C baseline y diffusion, y rechaza comparar ejecuciones con condiciones distintas.
- `benchmark_batches.py`: prueba varios tamaños de microbatch, cada uno en un
  proceso aparte (`--worker`, para sobrevivir a un OOM). `benchmark_configs` crea
  las configs y `summarize` hace la tabla de tokens/s y VRAM.
- `train_full.py`: `experiment_configs(suite, phase, all_seeds, budget)` genera
  una config por variante y seed, con la salida `runs/<nombre>_seed<N>[_budget]`,
  y `main()` las entrena en serie.

### Distribución de modelos

- `prepare_model_release.py`: `prepare()` reúne los checkpoints de
  `configs/app/demo.yaml` y el tokenizer en `runs/model_release/` y escribe
  `configs/app/model_assets.json` con tamaños y SHA-256.
- `download_models.py`: `download_asset()` descarga cada fichero de la release de
  GitHub a un temporal, comprueba el SHA-256 y solo entonces lo mueve a su sitio.
  Un fallo no destruye el fichero anterior.

### `src/app/`: demo (no importa nada de entrenamiento)

- `generate.py`
  - `local_path`, `select_device`: rutas relativas y elección de CPU/CUDA.
  - `_tokenizer(...)`: carga el tokenizer local y comprueba que coincide con el checkpoint.
  - `CheckpointGenerator`: carga un checkpoint en FP32 con el mismo sampler que la
    evaluación. `generate(prompt, seed, max_new_tokens)` devuelve el texto, los
    IDs, el tiempo y los parámetros.
  - `list_models`, `_choose_model`, `main`: la CLI (`--list`, `--model`,
    `--prompt`, `/models`, `/help`, `--output` en JSONL).
- `terminal.py`: `Terminal` dibuja la interfaz (cabecera, selector con flechas,
  paneles, animación de espera). Con `--plain` o `NO_COLOR`, texto plano.
- `demo.py` (raíz): solo llama a `src.app.generate.main`.

### Otros

- `conftest.py`: añade la raíz al `sys.path` para que `pytest` encuentre `src`.
- `tools/tiiac_check.py`: comprobador del curso (requirements fijados, seeds,
  smoke en < 5 min, README, AI_USAGE…). No forma parte del proyecto en sí.
- `reports/model_comparison/`: copias pequeñas de las evaluaciones D/E, para
  consultarlas sin descargar checkpoints.

## 6. Qué produce cada ejecución

| Quién | Carpeta | Ficheros |
|---|---|---|
| `run_probe` (A–D) | `runs/prueba_*` | `checkpoint.pt`, `report.json`, `steps.jsonl`, `sample.txt`, `failure.json` si falla |
| `run_full` (E) | `runs/full_*_seed42[_budget]` | `last.pt` (reanudar), `best.pt` (evaluar), `config.json`, `steps.jsonl`, `report.json` |
| `evaluate_full.py` | `runs/full_evaluation_fp32*` | `summary.json`, `generations.jsonl`, `prompts.json`, `blind_ratings.csv`, `blind_key.json`, `checkpoint_hashes.json` |
| `benchmark_generation.py` | `runs/generation_benchmark_d` | `summary.json`, `summary.md`, `samples.md`, `frontier.png`, `generations/` |

Un checkpoint contiene siempre `config` y `metadata` (manifest de datos), así que
basta con él para reconstruir el modelo: `construir_modelo(saved['config'])` y
después `load_state_dict(saved['model'])`.

## 7. Tests (`pytest tests/ -q`)

| Fichero | Qué garantiza |
|---|---|
| `test_shapes.py` | formas, que el batch no se mezcla (baseline y diffusion) y que todos los parámetros del baseline reciben gradiente; sobre el modelo real de `configs/smoke.yaml` |
| `test_reproducibilidad.py` | misma seed → mismos pesos y misma pérdida con ruido muestreado; seed distinta → ambos cambian; sobre el modelo real de `configs/smoke.yaml` |
| `test_diffusion.py` | máscara sin fuga del token objetivo, que solo se actualiza el bloque activo, rangos de σ, padding, que evaluar no altera el RNG, recarga del checkpoint, clamping, tamaños de C |
| `test_full_training.py` | reanudación exacta (CPU y CUDA FP16), acumulación = batch grande, cobertura exacta de una época, cache de test sin solapamiento, modo sequential |
| `test_codebook.py` | escalado y carga del codebook, y rechazo de hash, forma o tokenizer incorrectos |
| `test_generation_benchmark.py` | `denoise_next` = `denoise`, temperatura, métricas del benchmark |
| `test_demo.py`, `test_terminal.py` | la demo genera lo mismo que el sampler directo, recorte en EOS, restauración del terminal |
| `test_model_downloads.py` | verificación de hashes y que una descarga fallida no destruye lo existente |

## 8. Dónde mirar cuando…

- **…quiero cambiar un hiperparámetro**: en el YAML, nunca en el código.
- **…quiero entender la pérdida**: `loss_for` en `probes.py` y `forward`/`denoise` en `language.py`.
- **…quiero entender la generación diffusion**: `LanguageModel.generate`.
- **…un entrenamiento E se cortó**: `python scripts/train_full.py --phase train --budget dataset --resume`.
- **…quiero comparar modelos**: `reports/model_comparison/` (ya hecho) o `scripts/evaluate_full.py`.

## 9. Ficheros de la plantilla del curso

El commit inicial es la plantilla del profesor. Los ficheros de ejemplo que
el pipeline no usaba se eliminaron; siguen en el historial de git.

| Fichero de la plantilla | Para qué era | Qué lo sustituye en este proyecto |
|---|---|---|
| `src/data/loaders.py` | `construir_loaders` con un dataset sintético; sus reglas (split antes de transformar, normalización solo con train, augmentation solo en train) | `src/data/text.py: load_text` (fichero eliminado). Las reglas se cumplen: los splits son los oficiales y no hay normalización ni augmentation dependientes de los datos |
| `src/training/loop.py` | Bucle `entrenar`/`evaluar` de clasificación (CrossEntropy, accuracy) | `src/training/probes.py` y `src/training/full.py` (fichero eliminado) |
| `src/app/serve.py` | Esqueleto del aplicativo (`Predictor` + un `TODO`) | `src/app/generate.py` + `demo.py`. Respeta el mismo contrato: carga un checkpoint, responde y no importa `src/training/` |
| `ModeloPlaceholder` en `src/models/factory.py` | MLP de ejemplo | `src/models/language.py: LanguageModel` (`nombre: language`; clase eliminada) |
| `tests/test_shapes.py`, `tests/test_reproducibilidad.py` | Tests de forma y de seed sobre el MLP | Reescritos sobre el modelo real de `configs/smoke.yaml` |
| `configs/smoke.yaml`, `run.py`, `src/utils/*`, `conftest.py`, `tools/tiiac_check.py` | Estructura del curso | Se usan; su contenido se adaptó al proyecto |
