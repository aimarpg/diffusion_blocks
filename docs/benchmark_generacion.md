# Benchmark de generación

Compara la calidad del texto generado por baseline y diffusion con los mismos prompts del test
reservado (historias 2000-4000 de la validation oficial; `data/full_tokens`, ver `configs/datos/prepare_full.yaml`).
La continuación humana de cada historia es la referencia.

```bash
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_d.yaml          # ~90 min en RTX 2070
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_d.yaml --resume # reutiliza generaciones
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_d.yaml --report-only
```

### Modelos sobre TinyStories completo (E) y sus checkpoints intermedios

```bash
python scripts/prepare_pilot.py --config configs/prepare_tinystories_all.yaml   # caché idéntica a la del entrenamiento
python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_e.yaml   # ~6 h en RTX 2070
```

`configs/evaluacion/benchmark_generation_e.yaml` evalúa el baseline con embeddings entrenables y los dos
diffusion secuenciales (full y split) en sus checkpoints intermedios. Cada grupo asocia
*épocas de datos vistas por cada parámetro* → checkpoint. Diffusion se compara de forma pareada con el
baseline de sus mismas épocas (split al final ↔ baseline a 1/3 ↔ full en el milestone 01).
`progress.png` muestra Gen PPL y MAUVE frente a esas épocas. `frontier.png` usa el checkpoint final de cada grupo.
El test sale de `data/tinystories_all_tokens`, así que las cifras no son comparables con las de D.

## Qué mide

| Métrica | Qué es | Cómo leerla |
|---|---|---|
| Gen PPL | Perplejidad de la continuación, dado el prompt, según GPT-2 Large (revisión fijada) | Fluidez. Premia la repetición: leer siempre con la diversidad |
| MAUVE | Distancia entre la distribución de textos generados y la de textos humanos (características de GPT-2 Large) | Calidad y diversidad a la vez; 1 = indistinguible |
| Entropía, distinct-3, rep-4 | Diversidad léxica y degeneración repetitiva | Cuanto más cerca del valor humano, mejor |
| dup. seeds | Prompts con la misma continuación con dos seeds | Detecta si el ruido de diffusion no aporta variedad |

- El baseline se barre en temperatura (greedy, 0.7, 0.85 y 1.0). Así se ve su frontera calidad/diversidad y se
  comprueba si diffusion cae por encima o por debajo de ella. Una sola temperatura sesgaría la comparación.
- Los IC al 95 % salen de un bootstrap sobre prompts. Las comparaciones de Gen PPL son pareadas.
- BLEU/ROUGE no se usan: en generación abierta hay muchas continuaciones válidas y el solapamiento con
  una única referencia apenas se correlaciona con la calidad.
- La generación de diffusion solo calcula la posición objetivo (`denoise_next`). Es el mismo cálculo que el
  denoising completo, verificado con tokens idénticos en checkpoints D, y unas 2.5 veces más rápido o más.

## Resultados D (RTX 2070, 500 prompts, 128 tokens)

Figura: `runs/generation_benchmark_d/frontier.png`; tabla completa: `runs/generation_benchmark_d/summary.md`.

| Sistema | Gen PPL | MAUVE | Entropía | distinct-3 |
|---|---|---|---|---|
| Humano | 7.0 | — | 3.99 | 0.664 |
| Baseline small_ar T=0.7 | 10.0 | 0.94 | 3.88 | 0.463 |
| Baseline small_ar T=0.85 | 17.5 | 0.89 | 3.96 | 0.575 |
| Diffusion small_ar | 15.1 | 0.79 | 3.77 | 0.361 |
| Baseline smollm2 T=0.85 | 17.0 | 0.97 | 3.96 | 0.574 |
| Diffusion smollm2 | 14.3 | 0.76 | 3.80 | 0.338 |
| Diffusion random | 32.6 | 0.27 | 3.80 | 0.356 |

Con codebook semántico, diffusion queda por debajo de la frontera del baseline. Frente a T=0.7, que tiene
más diversidad, su Gen PPL es 1.5 veces mayor (IC95 1.46-1.56) y su MAUVE menor (0.76-0.79 frente a 0.94).
El codebook semántico reduce su Gen PPL a menos de la mitad (×0.44-0.46) y sube MAUVE de 0.27 a ~0.78.
Ninguna seed repite continuación. Las muestras de todos los modelos D siguen siendo poco coherentes, y
ninguna métrica automática mide la coherencia: hay que leer `samples.md`.

