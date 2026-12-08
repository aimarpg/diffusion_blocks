# Contexto del proyecto

<!--
Fichero de contexto para asistentes de IA (Claude Code, Copilot, Cursor…).
Se explica en la sesión A1 del 9 de noviembre.

Dos criterios para escribirlo:
  1. Va lo que le dirías a alguien que se incorpora hoy al proyecto.
  2. Si te encuentras repitiendo la misma corrección tres veces, esa
     corrección va aquí.

Dos páginas se leen enteras. Quince, no.
-->

## Qué es esto

Adaptación de DiffusionBlocks a una arquitectura SmolLM2-135M sobre TinyStories.
Objetivo inicial: validar ejecución, aprendizaje mínimo y recursos con pruebas A/B/C.
Después se construirá un comparador de generación de texto. Diseño en docs/pruebas_viabilidad.md.

## Restricciones del curso

- **Regla 5/20:** `python run.py --smoke` en menos de 5 min en CPU;
  el entrenamiento completo en menos de 20 min en una T4 de Colab gratuito.
- Todo entrenamiento se registra en Weights & Biases.
- Las semillas se fijan **solo** en `src/utils/seed.py`.
- Los hiperparámetros viven **solo** en `configs/`. Ninguno escrito a fuego.

## Cómo se ejecuta

```bash
python run.py --smoke                          # pipeline entero en miniatura
python run.py --config configs/e/baseline.yaml   # un entrenamiento E (suite: scripts/train_full.py)
pytest tests/ -q                               # tests
python tools/tiiac_check.py .                  # comprobador de reproducibilidad
```

## Convenciones

- Sin rutas absolutas, nunca.
- Toda función pública lleva docstring y anotaciones de tipo.
- **La normalización usa estadísticas de entrenamiento, no del conjunto completo.**
  Lo contrario es una fuga de datos: no da error e infla la métrica.
- El `data augmentation` se aplica a train, jamás a validación ni a test.
- `src/app/` no importa nada de `src/training/`: el aplicativo solo carga un
  checkpoint y responde.

## Lo que NO hay que tocar

- `src/data/splits.py`: los splits están congelados desde el hito H3.
- <lo que decidáis vosotros>

## Estado actual

<Actualiza esto cuando cambie. Es lo que evita que el asistente reinvente
piezas que ya existen.>

- Hecho: pruebas A/B/C configurables, Transformer con GQA/RoPE, denoising independiente, sampler, cache de texto y documentación. A/B usan fixture offline; C usa TinyStories y tokenizer oficial.
- Verificado en CPU Mac Intel/PyTorch 2.2.2: A/B pasan, 18 tests pasan y tiiac_check da 95/100. Codebook congelado en ambos pilotos; no importar aún pesos oficiales.
- Prueba D (configs/d/learn_*.yaml, 50k historias): baseline y diffusion con ruido reubicado pasan en RTX 2070. Con el ruido de C los bloques 1-2 tienen pérdida 0 desde el inicio (d=576): no reutilizar esos intervalos sin revisarlos.
- Sampler diffusion: clamping (`noise.clamp`) y decodificación de la predicción final; sin ello generaba ruido.
- En curso: medición de viabilidad C pendiente de hardware CUDA/T4.
- Pendiente: ejecutar C en T4, decidir embeddings/cabezas del experimento principal, evaluar calidad, fine-tuning y aplicativo.
- Código de ejemplo de la plantilla eliminado (ModeloPlaceholder, loop.py, loaders.py); test_shapes y test_reproducibilidad corren sobre el modelo real de configs/smoke.yaml. run.py ejecuta src/training/probes.py.

- Experimento E implementado: configs/e/{baseline,diffusion_*}.yaml, 30 capas (3×10 en diffusion), codebook congelado, acumulación por tokens, LR warmup/coseno, checkpoints last/best y reanudación de RNG/orden de datos. Launcher: scripts/train_full.py; guía: docs/full_training.md.
- E prepara 200k train + 2k validation + 2k test local reservado del split oficial validation. scripts/evaluate_full.py exporta métricas, continuaciones y plantilla de evaluación ciega; no usar test para ajustar hiperparámetros.
- Verificado E en RTX 5000 Ada/PyTorch 2.5.1: las tres variantes ejecutan 6 actualizaciones FP16 con secuencia 256 y batch efectivo 16, sin pasos omitidos (fixture offline, no evidencia de calidad). Preset course: 900 s de entrenamiento; extended: 3600 s, fuera de la regla 5/20. Entrenamiento real E y C en T4 pendientes.
- Verificación de implementación E (1-noviembre-2026): 26 tests pasan (incluye reanudación exacta CUDA FP16 y CPU), smoke A pasa y tiiac_check da 97/100. No se ha lanzado entrenamiento extenso E.
- Preset dataset añadido: --budget dataset recorre epochs completas (por defecto 1) sin límite temporal ni techo fijo de pasos. Deriva pasos del cache y no repite el batch final. Cobertura por modelo; diffusion reparte batches entre bloques. 28 tests pasan, incluyendo cobertura exacta y reanudación en modo época.
- Benchmark de microbatch: scripts/benchmark_batches.py compara 32/48 con acumulación 1 para las tres variantes; configs/e/batch_calibration.yaml declara candidatos. Procesos aislados, salidas separadas en runs/batch_calibration y tabla/comparison.json; no modifica configs de entrenamiento.

- Corrección de evaluación: configs/evaluacion/evaluate_e.yaml genera en FP32 como D, con salida runs/full_evaluation_fp32*. La configuración FP16 anterior se retiró (historial de git); no se cambian checkpoints ni precisión de entrenamiento.

- D reevaluado desde runs/Archive con configs/evaluacion/evaluate_d.yaml sobre el mismo test/prompts quick FP32 de E. Salidas runs/probe_d_evaluation_fp32_quick y comparación runs/probe_d_vs_full_dataset_quick (JSON/CSV y continuaciones emparejadas). D→E: baseline CE 2.833→1.836; loss_sigma_max original 4.905→3.627 y ajustado 4.359→3.177. Evaluación preliminar; cambian profundidad, datos y entrenamiento. 32 tests pasan. Cache externo opt-in verifica tokenizer, hash del subset train y ausencia de solapamiento con test.

- Demo CLI implementada: python demo.py (menú interactivo), --list, --model d-adjusted e-adjusted --prompt "...", --checkpoint y exportación JSONL con --output. Defaults/rutas en configs/app/demo.yaml; guía docs/demo_cli.md. src/app/generate.py no importa entrenamiento y solo carga checkpoint/tokenizer local. FP32 y sampler iguales a evaluación; seis checkpoints D/E verificados con coincidencia exacta de los 48 tokens de un prompt evaluado. 37 tests pasan. Evidencia local: runs/demo_validation/verification.json.
- Presentación CLI refinada: grupos D/E, acento cian automático en TTY, indicadores de actividad con tiempo, texto adaptado al ancho y resumen de generación. /models cambia el checkpoint durante la sesión; --plain y NO_COLOR desactivan color/animaciones. Sin nuevas dependencias; 37 tests pasan.
- CLI con interfaz de sesión: cabecera compacta, selector de modelos con flechas/Enter en TTY POSIX (números/nombres como fallback), compositor con contexto activo, paneles de respuestas y /help. Esc en /models conserva el modelo actual; historial solo en memoria. Restauración de termios/cursor verificada con pseudo-terminales; 40 tests pasan. Inferencia y configuración de generación sin cambios.

- Distribución de modelos preparada para GitHub Releases: scripts/prepare_model_release.py crea adjuntos en runs/model_release y configs/app/model_assets.json con hashes; scripts/download_models.py restaura modelos seleccionados y tokenizer en sus rutas originales con SHA-256 y reemplazo atómico. Configuración en configs/app/model_release.yaml y guía docs/model_release.md. Informes quick FP32 D/E copiados a reports/model_comparison, con hashes de los seis checkpoints contrastados. 46 tests pasan, incluyendo integridad, selección de modelos y preservación de archivos ante descargas fallidas. Publicación remota pendiente; no se incorporan pesos a Git.

- Codebook externo opcional (modelo.codebook): scripts/export_codebook.py extrae embeddings de SmolLM2-135M a data/codebooks/ (revisión fijada, SHA-256); src/models/codebook.py los carga congelados tras construir el modelo (normalize rows/global/none, center) y verifica forma, hash y tokenizer. Guía docs/codebook_externo.md. Diagnóstico D en RTX 2070 (configs/d/learn_*_smollm2.yaml, rows): baseline CE 2.846→1.952; diffusion loss_sigma_max 4.321→2.726, mismo tiempo y memoria. Pesos externos: diagnóstico, decidir si se admiten en el experimento principal. 52 tests pasan; tiiac_check 100/100.
- Codebook propio en dos etapas: scripts/train_codebook.py + configs/d/codebook_small_ar.yaml entrenan un baseline de 4 capas con embedding libre (configs/d/codebook_small_ar_train.yaml, 333 s, 3.6 GB) y exportan data/codebooks/small_ar_d.pt; etapa 2 en configs/d/learn_*_small_ar.yaml. D en RTX 2070: baseline CE 1.969 y diffusion loss_sigma_max 2.737, equivalente a SmolLM2 (1.952/2.726) sin pesos externos. Una seed. 53 tests pasan; tiiac 100/100.
- Benchmark de generación: scripts/benchmark_generation.py + configs/evaluacion/benchmark_generation_d.yaml (Gen PPL con GPT-2 Large fijado, MAUVE, diversidad, barrido de temperatura del baseline, 500 prompts del test de data/full_tokens). Guía docs/benchmark_generacion.md; resultados en runs/generation_benchmark_d. D: diffusion con codebook semántico queda bajo la frontera del baseline (Gen PPL ×1.5 frente a T=0.7, MAUVE 0.76-0.79 frente a 0.94). generate() admite temperature (solo baseline) y diffusion usa denoise_next, verificado con tokens idénticos. Sin juez LLM de pago (descartado). 56 tests pasan; tiiac 100/100.
- Entrenamiento de bloques por fases: entrenamiento.block_schedule (interleaved|sequential) y block_data (split|full) en src/training/full.py. sequential deja en GPU solo el bloque activo y su AdamW; split reproduce exactamente el reparto intercalado (actualización k → bloque k % 3), full da a cada bloque la época entera (3× actualizaciones). best.pt combina el mejor estado de cada bloque. Configs configs/e/full_diffusion_sequential_{split,full}.yaml y suite configs/f/suite_sequential.yaml; guía en docs/full_training.md. RTX 2070, batch 8: pico 4.57→3.62 GB, mismo throughput. 59 tests pasan.

- Baseline con embeddings entrenables completado en RTX 5000 Ada (FP16, batch 32) con `configs/f/baseline_trainable_embeddings.yaml`. Una época sobre 1.799.248 historias únicas de TinyStories: 68.418 pasos, 68.396 actualizaciones y 22 pasos omitidos por el escalado FP16. CE de validación 11,3248 → 1,1592 y perplejidad final 3,1874. Mejor CE 1,1589 en el paso 68.100. Test reservado pendiente de evaluar.
- Artefactos en `runs/full_baseline_tinystories_all_trainable_embeddings`, con `last.pt`, `best.pt`, dos checkpoints intermedios, `report.json` y `steps.jsonl`. Los cuatro checkpoints se abren y pasan la comprobación de integridad. `last.pt` contiene 68.396 pasos de AdamW para los embeddings compartidos y sus 49.152 filas difieren de la inicialización. W&B offline `kgvcr43p` contiene los 68.418 pasos, 229 mediciones de validación y código de salida 0.
- La preparación de la caché escribe una historia JSON por línea y publica el manifiesto al terminar. Las cachés nuevas se leen por tandas y las anteriores siguen siendo compatibles. Un arranque sin caché válida deja libre el directorio de salida. 53 tests pasan, incluidos CUDA y la comparación de cachés de ambos formatos.

- Comparador web local en `src/app/`. Se ejecuta con `python -m src.app.serve` tras instalar `requirements-web.txt`. Ofrece 12 checkpoints completos de `models-v2`, agrupados por método de entrenamiento. Verifica y descarga bajo demanda los archivos que falten y los guarda en `runs/web_model_cache`. Comparte el generador FP32 de la CLI, mantiene un solo modelo cargado, muestra una gráfica de tokens por segundo debajo de cada continuación y conserva los resultados D/E guardados. Configuración en `configs/app/web_demo.yaml` y guía en `docs/web_demo.md`.
