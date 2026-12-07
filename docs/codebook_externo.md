# Codebook externo

El embedding es a la vez entrada, espacio de difusión y cabeza de salida, y está congelado
para que los bloques sigan siendo independientes. Por defecto es gaussiano aleatorio, sin
estructura semántica. `modelo.codebook` permite sustituirlo por una matriz preentrenada,
que también queda congelada.

```bash
python scripts/export_codebook.py --config configs/d/codebook_smollm2.yaml   # -> data/codebooks/smollm2_135m.pt
python run.py --config configs/d/learn_baseline_smollm2.yaml
python run.py --config configs/d/learn_diffusion_smollm2.yaml
```

```yaml
modelo:
  codebook:
    path: data/codebooks/smollm2_135m.pt   # relativa; no va a Git
    sha256: 7bb0a4ea...                     # opcional; se verifica antes de entrenar
    normalize: rows                         # none | global | rows
    center: false
```

- La sustitución ocurre tras construir el modelo: el resto de pesos coincide con la ejecución aleatoria de la misma seed.
- Se comprueba la forma y que el tokenizer/revisión del codebook sean los de los datos.
- El codebook queda en el `state_dict`: la demo y la evaluación no necesitan el fichero.
- `rows` fija cada fila a norma `sqrt(d)·sigma_data`, como el init aleatorio en promedio, y conserva
  la calibración del ruido: la recuperabilidad frente a σ es casi idéntica a la del codebook aleatorio
  (acc. argmax con σ=0.2: 0.71 frente a 0.75). `center: true` acerca los vecinos (cos 0.82 frente a 0.74) y desplaza
  la transición a σ menores; habría que reajustar el ruido. `global` conserva normas relativas y el
  argmax falla incluso con poco ruido (0.75 con σ=0.05): desaconsejado.

## Resultado en D (RTX 2070, 3000 pasos, validación)

| Variante | Codebook aleatorio | SmolLM2 `rows` |
|---|---|---|
| Baseline CE | 2.846 | 1.952 |
| Diffusion `loss_sigma_max` | 4.321 | 2.726 |
| Diffusion bloques 0/1/2 | 3.80 / 2.27 / 0.47 | 2.37 / 1.51 / 0.35 |

Memoria pico y tiempo sin cambios. Las curvas siguen bajando al final. Los embeddings proceden de
un preentrenamiento externo: es un diagnóstico de que el codebook limita el aprendizaje, no un
resultado autocontenido.

## Codebook propio: AR pequeño en dos etapas

Etapa 1: un baseline de 4 capas (el tamaño de un bloque de D) con embedding entrenable, solo
sobre train. Su embedding se exporta y la etapa 2 lo usa congelado, así que la independencia de los
bloques se mantiene.

```bash
python scripts/train_codebook.py --config configs/d/codebook_small_ar.yaml   # etapa 1 + data/codebooks/small_ar_d.pt
python run.py --config configs/d/learn_baseline_small_ar.yaml
python run.py --config configs/d/learn_diffusion_small_ar.yaml
```

`--export-only` reexporta desde el checkpoint de la etapa 1 sin reentrenar. El fichero guarda el
tokenizer de los datos, el hash del checkpoint y el número de actualizaciones.

Etapa 1 en RTX 2070: 3000 pasos, 333 s, pico 3.6 GB (menos que un bloque de difusión, 4.55 GB),
CE de validación 2.108. Etapa 1 más difusión: unos 15 min.

| Variante | Aleatorio | SmolLM2 | AR pequeño |
|---|---|---|---|
| Baseline CE | 2.846 | 1.952 | 1.969 |
| Diffusion `loss_sigma_max` | 4.321 | 2.726 | 2.737 |
| Diffusion bloques 0/1/2 | 3.80 / 2.27 / 0.47 | 2.37 / 1.51 / 0.35 | 2.33 / 1.37 / 0.30 |

Con una sola seed, las diferencias SmolLM2/AR pequeño están dentro del ruido. Las pérdidas por bloque
dependen de la geometría del codebook, así que entre codebooks solo es comparable `loss_sigma_max`.
