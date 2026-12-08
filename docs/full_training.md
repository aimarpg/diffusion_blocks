# Experimento de entrenamiento completo con 30 capas

Este experimento entrena desde cero con las dimensiones de SmolLM2-135M: 30 capas,
ancho 576, MLP 1536, 9 cabezas de atención, 3 cabezas KV y vocabulario de 49152 tokens.
El baseline tiene una pila de 30 capas. Cada modelo de difusión tiene tres bloques
independientes de 10 capas. Sus adaptadores añaden parámetros: el baseline tiene
134.515.008 parámetros en total y cada modelo de difusión, 144.628.992. La tabla
aleatoria compartida entre embeddings y salida permanece congelada en todas las
variantes. No se importan pesos preentrenados de SmolLM2.

Las tres configuraciones son `configs/e/full_baseline.yaml`,
`configs/e/full_diffusion_original.yaml` y `configs/e/full_diffusion_adjusted.yaml`.
Se conservan las configuraciones de ruido de difusión de D. El ruido original es
una ablación: anteriormente, dos bloques tenían pérdida cero sin aprender. E registra
este comportamiento como `inactive_blocks`; no aborta el experimento por este
hallazgo esperado. Las pruebas A/B/C/D existentes no cambian.

## 1. Entorno y verificación de GPU sin conexión

Ejecuta los comandos desde la raíz del repositorio en un entorno CUDA. Se recomienda
Python 3.11; la verificación también se ejecutó con Python 3.12 en este entorno de trabajo.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -m pytest tests/ -q
python run.py --smoke
python scripts/train_full.py --phase verify
```

`verify` utiliza los datos de prueba sintéticos con tokens de byte, las dimensiones
completas del modelo, FP16, longitud de secuencia 256, microlote 2 y acumulación 8.
Realiza seis intentos de actualización del optimizador por modelo (dos por bloque
de difusión), registra en W&B sin conexión y comprueba la ejecución en GPU y el
guardado de checkpoints sin descargar TinyStories. No mide la calidad del lenguaje.
Sus artefactos se guardan en `runs/verify_full_*_seed42/`.

Si se interrumpió una fase, repite su comando con `--resume`. Las ejecuciones nuevas
rechazan sobrescribir un directorio de salida que no esté vacío. La verificación ya
realizada en este entorno tiene artefactos; utiliza `--resume` para volver a esas salidas.

## 2. Preparar los datos compartidos una sola vez

```bash
python scripts/prepare_pilot.py --config configs/datos/prepare_full.yaml
```

La preparación descarga y tokeniza 200.000 historias únicas del conjunto oficial de
entrenamiento y 4.000 historias únicas del conjunto oficial de validación. Las primeras
2.000 historias de validación se utilizan durante el entrenamiento; las siguientes
2.000 se reservan como `test` local. Se eliminan los duplicados de cada partición
respecto a las particiones seleccionadas anteriormente. Se trata de una partición
local reservada explícitamente del conjunto oficial de validación, no de un split
de test oficial de TinyStories. Excluye las primeras 500 historias de validación
utilizadas en D.

`data/full_tokens/manifest.json` registra los SHA de los commits resueltos del dataset
y del tokenizer, los recuentos y los hashes SHA256, incluidos los datos reservados y
los archivos del tokenizer. Todos los métodos utilizan esta misma caché. Conserva
la caché y el manifiesto para reproducir los datos exactos; la preparación rechaza
una salida con un manifiesto existente. No se modifica el módulo de splits congelados.

## 3. Calibrar con datos reales

```bash
python scripts/train_full.py --phase calibrate
```

Ejecuta los tres modelos secuencialmente, con los ajustes de lote y contexto del
entrenamiento, hasta 42 actualizaciones o 240 segundos de entrenamiento por modelo.
Los informes se guardan en `runs/calibrate_full_*_seed42/report.json`. Revisa `profile`,
`training_tokens_per_second`, los picos de memoria, `skipped_updates`, las pérdidas
iniciales de los bloques y las actualizaciones reales de `updates_per_block`. La
medición de rendimiento excluye las primeras 12 actualizaciones; los picos de memoria
asignada y reservada incluyen entrenamiento y validación después de la evaluación
inicial. La evaluación inicial y la escritura de checkpoints no forman parte de la
medición de rendimiento del optimizador.

El lote efectivo es de 2 secuencias × 8 microlotes acumulados = 16 secuencias por
intento de actualización del optimizador, salvo los lotes parciales al final de una
época. Los gradientes se ponderan por el número de tokens válidos, para que el relleno
y los lotes parciales no distorsionen el objetivo. Cada intento selecciona un bloque
de difusión; el siguiente intento selecciona el siguiente bloque. La escala inicial
de pérdida en FP16 es configurable y su valor predeterminado es 1024.

Si falta memoria, reduce el microlote y aumenta proporcionalmente la acumulación en
las tres configuraciones. Mantén el mismo lote efectivo. Repite la calibración con
un nombre de salida nuevo (cambia el nombre del experimento en las configuraciones),
ya que esto afecta al rendimiento. El parámetro actual `profile_warmup_steps` solo
excluye pasos de la medición de rendimiento; `lr_warmup_updates` implementa el
calentamiento real de la tasa de aprendizaje, de forma independiente por optimizador.

## 4. Entrenar las tres variantes

Ejecución con el presupuesto del curso y la primera semilla:

```bash
python scripts/train_full.py --phase train
```

Utiliza hasta 30.000 intentos de actualización del optimizador o 900 segundos acumulados
de la fase de entrenamiento por modelo, lo que ocurra primero. La validación y la
escritura periódica de checkpoints cuentan dentro de ese tiempo. La preparación,
la evaluación inicial y la finalización añaden tiempo adicional.
`presupuesto.total_seconds` es un criterio de 1.200 segundos para el pipeline que se
incluye en el informe; no es un mecanismo de interrupción ni una garantía de cumplir
el límite en T4. El cierre de W&B y las importaciones del proceso también requieren
medición del tiempo real transcurrido. Esta estación de trabajo no es una T4.

Para una ejecución exploratoria más larga en la estación de trabajo:

```bash
python scripts/train_full.py --phase train --budget extended
```

El preset explícito `extended` permite 3.600 segundos de entrenamiento por modelo y
compara el tiempo total con un criterio de 4.500 segundos. **Este preset supera el
presupuesto de 20 minutos del curso** y utiliza directorios de salida separados
`*_extended`. Inicia un experimento independiente desde cero; no continúa
automáticamente los pesos de la ejecución con presupuesto del curso. Los presupuestos
y las semillas están en `configs/e/full_experiment.yaml`.

Antes de la ejecución principal, utiliza el rendimiento medido en la calibración para
elegir un `max_steps` adecuado en la configuración de cada modelo. El valor predeterminado
de 30.000 es un límite y el horizonte del programa de la tasa de aprendizaje, no una
garantía de alcanzarlo. La tasa de aprendizaje aumenta gradualmente durante las
primeras 100 actualizaciones exitosas por optimizador y después decae con un coseno
hasta el 10 % de su valor inicial a lo largo de ese horizonte. En una ejecución limitada
por tiempo, el programa puede detenerse antes de alcanzar su mínimo. Si eliges límites
de pasos diferentes para ejecuciones con el mismo tiempo, registra esas decisiones.

Para tres semillas de entrenamiento (42, 43, 44):

```bash
python scripts/train_full.py --phase train --budget extended --all-seeds
```

Esto lanza nueve ejecuciones secuenciales en una GPU. Utiliza la primera semilla para
comprobar que la configuración funciona antes de consumir el presupuesto mayor.
El entrenamiento utiliza W&B sin conexión de forma predeterminada; estas ejecuciones
son experimentos reales registrados. Para subirlas:

```bash
wandb login
wandb sync wandb/offline-run-*
```

Para registrar en línea, establece `wandb.modo: online` en las configuraciones de los
modelos antes de empezar.

## 5. Reanudar de forma segura

Repite el mismo comando de lanzamiento con `--resume`:

```bash
python scripts/train_full.py --phase train --budget extended --resume
python scripts/train_full.py --phase train --budget extended --all-seeds --resume
```

Se continúa desde los checkpoints existentes; las variantes sin checkpoint empiezan
normalmente. Las ejecuciones que ya alcanzaron el límite de pasos o tiempo no realizan
más actualizaciones del optimizador. Antes de continuar se comprueban la configuración,
la semilla, la arquitectura, los hashes de los datos, el modelo de GPU y la versión de
PyTorch. No se garantiza reproducibilidad exacta entre máquinas o versiones diferentes.
Cada invocación reanudada abre una ejecución de W&B con el mismo nombre de experimento
y continúa la numeración global de pasos; el archivo local `steps.jsonl` se concilia
con el checkpoint guardado.

Un checkpoint restaura el modelo, los estados de AdamW, el escalador, los recuentos de
actualizaciones exitosas y tokens, el siguiente bloque activo, el estado del generador
de números aleatorios (RNG), la permutación y el cursor de la época actual, y el generador
para la siguiente época. La tasa de aprendizaje se deriva del número de actualizaciones
exitosas. Una interrupción a mitad de una actualización vuelve al último punto guardado
entre actualizaciones del optimizador; se repite el trabajo no guardado. `num_workers`
debe permanecer en cero para esta implementación del flujo de datos.

Para dar más tiempo a la *misma* ejecución después de alcanzar su límite temporal,
aumenta `max_train_seconds` y `total_seconds` en el presupuesto seleccionado de la
suite y reanuda con la misma fase, presupuesto y semilla. Mantén `max_steps` y todos
los ajustes científicos sin cambios; la reanudación rechaza deliberadamente los
cambios en el horizonte del programa de la tasa de aprendizaje.

También se puede utilizar una configuración independiente con el punto de entrada habitual:

```bash
python run.py --config configs/e/full_baseline.yaml
python run.py --config configs/e/full_baseline.yaml --resume runs/full_baseline/last.pt
```

Las salidas independientes difieren de las de la suite (`runs/full_baseline` frente a
`runs/full_baseline_seed42`). Utiliza la suite de forma consistente para la evaluación
predeterminada.

## 6. Comparar las pérdidas en datos reservados y el texto generado

Empieza con la evaluación rápida del preset con el que se haya entrenado:

```bash
python scripts/evaluate_full.py --quick
python scripts/evaluate_full.py --budget extended --quick
```

Elige el comando que corresponda al presupuesto de entrenamiento. El modo rápido
utiliza diez prefijos de historias reservadas, 48 tokens de continuación, una semilla
de generación y 16 lotes de test. Es una evaluación preliminar, no la comparación final.

Evaluación completa:

```bash
python scripts/evaluate_full.py
python scripts/evaluate_full.py --budget extended
```

La evaluación completa utiliza 100 prefijos fijos de distintas historias reservadas,
128 tokens nuevos y tres semillas de generación por modelo de difusión. El baseline
utiliza selección voraz y se genera una vez por prompt, porque su salida no depende de
la semilla. La difusión es estocástica por su ruido inicial; utiliza ocho pasos de
Euler por bloque, recorte de valores (clamping) y decodificación de la predicción final
del denoiser. El sampler calcula actualmente un número fijo de tokens; las continuaciones
visibles se truncan en el primer EOS y se registra esa posición. La latencia incluye
todos los tokens calculados, también los posteriores a EOS.

Para evaluar todas las semillas de entrenamiento, añade `--all-seeds`. Para reanudar
una evaluación interrumpida sin regenerar las muestras completadas, repite exactamente
el mismo comando con `--resume`. Las comprobaciones SHA256 de los checkpoints impiden
mezclar generaciones de pesos diferentes. La evaluación completa de difusión puede
tardar bastante más que el entrenamiento: no hay caché KV y cada token requiere varias
pasadas del denoiser. La evaluación tiene su propio presupuesto y queda fuera del
presupuesto de entrenamiento.

Las salidas FP32 predeterminadas se guardan en `runs/full_evaluation_fp32/`, con los
sufijos `_extended`, `_all_seeds` y `_quick` cuando se seleccionan:

| Artefacto | Contenido |
| --- | --- |
| `summary.json` | Métricas por modelo en datos reservados, repetición, salidas vacías y rendimiento de generación |
| `generations.jsonl` | Prompt, continuación, IDs de tokens sin procesar, modelo, semilla, tiempos y primer EOS |
| `blind_ratings.csv` | Muestras anónimas barajadas de forma determinista y campos vacíos para valoraciones humanas |
| `blind_key.json` | Correspondencia de IDs anónimos con modelo y semilla; no mostrar a los evaluadores |
| `prompts.json` | Prefijos exactos de tokens compartidos |
| `checkpoint_hashes.json` | Identidades exactas de los checkpoints para evaluar o reanudar |
| `config.json` | Ajustes de evaluación resueltos |

Valora coherencia, gramática, pertinencia y consistencia de la historia con una escala
acordada antes de abrir la clave. Termina o reanuda la generación antes de introducir
valoraciones, ya que la reanudación reconstruye la plantilla. Compara los mismos IDs
de prompt entre modelos; las distintas semillas de difusión son muestras repetidas,
no entrenamientos independientes.

La entropía cruzada (CE) y la perplejidad del baseline miden la verosimilitud del siguiente
token. Las pérdidas de los bloques de difusión son métricas de eliminación de ruido y
no son comparables con la perplejidad del baseline ni directamente entre distribuciones
de ruido diferentes. `loss_sigma_max` es solo un diagnóstico aproximado y optimista,
no una verosimilitud equivalente. La comparación entre métodos debe centrarse en las
valoraciones ciegas de las salidas y la eficiencia de generación.

## Artefactos de entrenamiento e interpretación

Cada ejecución contiene `config.json`, `steps.jsonl`, `report.json`, `last.pt` y `best.pt`.
`last.pt` permite reanudar en su directorio de salida original. `best.pt` se selecciona
según la CE de validación del baseline o `loss_sigma_max` de difusión, respectivamente,
y se utiliza para inferencia y evaluación. Ambos contienen el estado completo del
optimizador y pueden ocupar varios GB por ejecución; reserva espacio en disco para
todas las semillas. Los pesos de los modelos siguen excluidos de Git.

Presenta la calidad con el mismo presupuesto temporal junto con los tokens y las
actualizaciones por bloque. El mismo número de intentos no implica el mismo número de
actualizaciones por capa: una actualización del baseline entrena 30 capas, mientras
que una de difusión entrena 10. El experimento predeterminado utiliza el mismo tiempo
máximo de la fase de entrenamiento, pero también puede detenerse al alcanzar el límite
de pasos. `report.json` registra la exposición real a los datos, la finalización y los
tiempos, sin afirmar que se haya alcanzado la convergencia.

El experimento conserva el codebook congelado y las programaciones de ruido original
y ajustada. Cambiar los embeddings o elegir una programación mejor después de examinar
las salidas de datos reservados requeriría un nuevo experimento, utilizando validación
para el ajuste y reservando test para la evaluación final. La interpretación científica
y la discusión del curso siguen siendo responsabilidad de los autores del proyecto.

## Verificación de la implementación (1 de noviembre de 2026)

En RTX 5000 Ada de 32 GB, Python 3.12 y PyTorch 2.5.1 con versión fijada:

- Pasaron 26 tests, incluidos los de equivalencia exacta entre entrenamiento interrumpido
  y continuo en CPU y CUDA FP16 para ambos métodos, acumulación ponderada por tokens,
  integridad de datos reservados, reanudación de evaluación y recuperación de un registro
  de entrenamiento con escritura incompleta.
- Pasó el `--smoke` existente en CPU; el comprobador de reproducibilidad obtuvo 97/100.
- Las tres variantes de 30 capas ejecutaron seis intentos de actualización del optimizador
  en FP16 con longitud de secuencia 256 y lote efectivo 16, utilizando datos sintéticos
  sin conexión. El baseline aplicó seis actualizaciones; ambas variantes de difusión
  aplicaron dos por bloque. Ninguna omitió actualizaciones. El pico de memoria asignada
  fue aproximadamente de 3,0 GB para el baseline y 2,7 GB para difusión. Estas cifras
  no sustituyen la calibración con datos reales tokenizados.
- No se lanzaron la preparación completa de la caché de TinyStories ni el entrenamiento
  prolongado de E. Sigue sin medirse el cumplimiento del presupuesto del curso en T4
  con la arquitectura completa.

## Entrenar con las 200.000 historias completas

El preset `extended` tiene un límite de una hora de entrenamiento **por variante**
(unas tres horas entre las tres ejecuciones secuenciales, más preparación y finalización)
y también se detiene al alcanzar el límite de pasos configurado. No garantiza recorrer
todo el dataset.

Para procesar cada ventana de entrenamiento una vez por modelo, utiliza el preset `dataset`:

```bash
python scripts/train_full.py --phase train --budget dataset
python scripts/train_full.py --phase train --budget dataset --resume
python scripts/evaluate_full.py --budget dataset --quick
python scripts/evaluate_full.py --budget dataset
```

El segundo comando solo es necesario para reanudar una interrupción. Este preset no
tiene límite temporal. Deriva el número de actualizaciones de las ventanas tokenizadas
reales, el tamaño del microlote y la acumulación, sustituyendo el límite habitual de
`max_steps`. Cada ventana de las 200.000 historias de entrenamiento seleccionadas se
visita una vez; la última acumulación parcial termina al final de la época en lugar
de repetir ejemplos. El horizonte de la tasa de aprendizaje utiliza este número de
actualizaciones derivado. `report.json` incluye `training_windows`, `target_steps` y
`epochs_completed`.

La difusión conserva el entrenamiento rotatorio de bloques: el modelo en conjunto
realiza una pasada completa por el dataset y cada bloque recibe aproximadamente un
tercio de sus lotes. Esto iguala la exposición al dataset por modelo, no supone una
pasada completa por bloque. Las actualizaciones del optimizador omitidas en FP16
siguen registrándose por separado de la cobertura de datos.

`configs/e/full_experiment.yaml` establece `budgets.dataset.epochs: 1`. Aumenta ese valor
**antes de empezar** para realizar más pasadas; cambiarlo al reanudar se rechaza porque
modifica el horizonte de la tasa de aprendizaje. Añade `--all-seeds` para las tres
semillas de entrenamiento configuradas. Las salidas utilizan el sufijo `_dataset`,
separado de las ejecuciones con presupuesto del curso o `extended`.

La duración real depende del número de ventanas tokenizadas y de la velocidad medida;
200.000 historias no equivalen a 200.000 actualizaciones del optimizador. Utiliza la
calibración con datos reales para estimar el tiempo. Este modo puede superar el requisito
de 20 minutos del curso y está destinado al experimento solicitado con el dataset completo.

Verificación del modo por épocas: pasan 28 tests, incluidos los de cobertura completa
de ventanas sin repetición, lotes finales parciales y reanudación exacta para ambos métodos.

## Comparar microlotes de 32 y 48

```bash
python scripts/benchmark_batches.py
```

Ejecuta seis calibraciones secuenciales: las tres variantes con microlote 32 y después
las tres con 48, utilizando acumulación 1. Los candidatos se declaran en
`configs/e/batch_calibration.yaml`; no se modifican los YAML de entrenamiento ni las
salidas de calibraciones anteriores. Cada proceso hijo comienza con un contexto CUDA
nuevo, de modo que un candidato fallido o sin memoria no contamine las mediciones
siguientes. Cada ejecución utiliza el presupuesto de calibración habitual (42 intentos
de actualización / 240 segundos), excluyendo los primeros 12 intentos del rendimiento
registrado.

La tabla final muestra tokens por segundo, GiB asignados y reservados, y actualizaciones
omitidas. Los resultados y checkpoints están en `runs/batch_calibration/`, con un
`comparison.json` conjunto. Un candidato fallido se marca como `failed`; las mediciones
incompletas o con actualizaciones omitidas se marcan como `check` y no deben declararse
ganadoras. Compara tamaños de lote dentro de la misma variante. El rendimiento se
calcula con tokens válidos; los lotes efectivos difieren (32 frente a 48), por lo que
se trata de una prueba de rendimiento, no de evidencia de calidad de aprendizaje equivalente.

```bash
python scripts/benchmark_batches.py --report-only
python scripts/benchmark_batches.py --resume
python scripts/benchmark_batches.py --dry-run
```

El primer comando vuelve a mostrar los resultados registrados; el segundo continúa
las ejecuciones interrumpidas y omite las completadas; el tercero muestra las seis
configuraciones sin entrenar. Un candidato que falla repetidamente por falta de memoria
(OOM) necesita un lote menor, no reanudaciones repetidas. Después de seleccionar un lote
que quepa en memoria y funcione bien en los tres modelos, establece `datos.batch_size`
y `entrenamiento.gradient_accumulation_steps: 1` en las tres configuraciones principales
antes de iniciar el entrenamiento completo. La prueba de rendimiento no cambia estos ajustes.

## Corrección de la precisión de generación

El evaluador completo activaba inicialmente autocast FP16 para generar. El sampler de
la prueba D funcionaba en FP32, por lo que esto introducía una diferencia innecesaria
en la evaluación. `configs/evaluacion/evaluate_full.yaml` utiliza ahora `precision: fp32` y la raíz
de salida independiente `runs/full_evaluation_fp32`. La precisión del entrenamiento y
los checkpoints no cambian; la evaluación de pérdida en datos reservados ya utilizaba
FP32. La configuración FP16 anterior se conserva en el historial de Git y los
artefactos de evaluación siguen en sus rutas originales.

```bash
python scripts/evaluate_full.py --budget dataset --quick
```

La nueva ejecución utiliza los mismos checkpoints, prompts, semillas, intervalos de
ruido y pasos del sampler. Sus salidas están en
`runs/full_evaluation_fp32_dataset_quick/`. Esto aísla la precisión de generación;
por sí solo no demuestra que la precisión causara diferencias en la calidad percibida.
FP32 coincide con la precisión aritmética de D, pero no iguala su conjunto de prompts
diferente ni su arquitectura entrenada más pequeña.

La nueva evaluación rápida en FP32 completó las 30 generaciones con hashes de checkpoints,
prompts y demás ajustes de evaluación idénticos. La comparación exacta de tokens generados
dio estos resultados: baseline 10/10 sin cambios; difusión ajustada 10/10 sin cambios;
difusión original 9/10 sin cambios (cambió `prompt_id` 8). Los resultados están en
`runs/full_evaluation_fp32_dataset_quick/precision_comparison.json`. Esta comprobación
aísla la precisión aritmética para estas muestras; no es una evaluación general de sus
efectos ni una comparación con los checkpoints de D.

## Reevaluar los checkpoints subidos de la prueba D sobre el test reservado de E

```bash
python scripts/evaluate_full.py --config configs/evaluacion/evaluate_probe_d.yaml --quick
```

Esta configuración lee los tres checkpoints originales de 12 capas de `runs/Archive/`
y escribe artefactos independientes en `runs/probe_d_evaluation_fp32_quick/`. Conserva
su configuración de entrenamiento y utiliza la evaluación rápida FP32 de E: la misma
caché de test, diez prefijos de 16 tokens, 48 tokens de continuación, semilla 456,
dieciséis lotes de dos secuencias y ocho pasos de Euler por bloque de difusión con
clamping. Utiliza `--resume` después de una interrupción.

La opción explícita `external_test_cache` mantiene por defecto las comprobaciones
habituales de igualdad de caché. Para la evaluación externa exige, en su lugar,
coincidencia en las revisiones del dataset y del tokenizer, los IDs de tokens y los
hashes de los archivos del tokenizer. Reconstruye el subconjunto de entrenamiento del
checkpoint a partir del prefijo de entrenamiento de la caché de evaluación, comprueba
su SHA256 original y rechaza el solapamiento de historias entre train y test. El
cargador habitual sigue validando los hashes de los archivos de caché. Esta opción se
limita deliberadamente a subconjuntos de entrenamiento verificables como prefijos de
la caché compartida.

Compara con `runs/full_evaluation_fp32_dataset_quick/`, en lugar de los artefactos
anteriores de generación FP16. Los artefactos subidos de D son checkpoints finales;
los de E utilizan los mejores checkpoints según validación. D y E difieren en
profundidad (12 frente a 30 capas), historias de entrenamiento (50.000 frente a 200.000),
actualizaciones, tamaño de lote y programa de la tasa de aprendizaje. Su comparación
no aísla el efecto del tamaño del dataset. La evaluación rápida es preliminar y la CE
de eliminación de ruido no es la perplejidad de un modelo de lenguaje. La velocidad de
generación de ejecuciones separadas es descriptiva, no una prueba controlada de inferencia.

La comparación rápida completada se exporta a
`runs/probe_d_vs_full_dataset_quick/comparison.json` y `comparison.csv`.
`matched_generations.csv` empareja los seis modelos para cada prompt. Se comprobaron
los ajustes exactos de evaluación y los IDs de prompt frente a los resultados FP32
existentes de E antes de combinarlos; no se volvió a ejecutar E. La CE del baseline
de D es 2,83345 (perplejidad 17,004), frente a una CE de E de 1,83563 (perplejidad 6,269).
`loss_sigma_max` con ruido original es 4,90488 frente a 3,62724; con ruido ajustado,
4,35902 frente a 3,17702. Se completaron las 30 continuaciones de D y pasan los 32 tests
del proyecto. El texto generado sigue requiriendo evaluación humana. Los tiempos son
descriptivos: las evaluaciones se ejecutaron por separado y los tests compartieron
brevemente la GPU durante la evaluación de D.

## Entrenar los bloques de difusión por fases

Los bloques se entrenan en orden. Durante el entrenamiento solo el bloque activo y
su estado de AdamW permanecen en la GPU. Los bloques terminados pasan a la CPU.
Las claves de `entrenamiento` regulan el orden y el reparto de los datos. Si faltan,
se usa el modo intercalado para poder reanudar checkpoints anteriores.

| `block_schedule` | `block_data` | Datos por bloque | Actualizaciones |
|---|---|---|---|
| `interleaved` (por defecto) | `split` (por defecto) | Cada bloque recibe un tercio distinto, según `k % 3` | Una época en total |
| `sequential` | `split` | El mismo reparto y orden por bloque que en el modo intercalado | Una época en total |
| `sequential` | `full` | Cada bloque recorre la época completa en el mismo orden | Una época por bloque |

```bash
python scripts/train_full.py --config configs/e/full_sequential.yaml --phase verify
```

Para el entrenamiento completo, prepara primero `data/tinystories_all_tokens` con
`python scripts/prepare_pilot.py --config configs/prepare_tinystories_all.yaml` si falta
la caché. La primera etapa entrena un baseline de cuatro capas durante una época sobre
las primeras 599.749 historias únicas de train, un tercio redondeado hacia abajo de las
1.799.248 historias de la caché. Exporta el embedding desde `last.pt` al terminar la
época. Las dos variantes de difusión cargan el mismo codebook congelado con
normalización por filas. La suite ejecuta `split` y después `full`.

```bash
python scripts/train_codebook.py --config configs/e/codebook_small_ar_tinystories_third.yaml --resume && \
python scripts/train_full.py --config configs/e/full_sequential.yaml --phase train --budget dataset --resume
```

El preset `verify` usa la fixture local y se puede ejecutar antes de tener el codebook.

- Cada fase comienza desde el principio de la secuencia de lotes. En modo `split`, se
  saltan las actualizaciones de los otros bloques sin materializar los lotes.
- Si hay un límite de tiempo en `max_train_seconds`, se reparte por igual entre las fases.
- La validación periódica y la de fin de fase miden `loss_block_b` para el bloque activo.
  `best.pt` reúne los mejores pesos de cada bloque y `last.pt` conserva los pesos finales.
  Al terminar se validan todos los bloques y se registra `loss_sigma_max`.
- `report.json` añade `block_schedule`, `block_data`, las épocas recorridas en cada fase
  y `training_peak_allocated_bytes`, medido antes de la validación final.
- Las variantes `split` y `full` guardan dos estados de cada bloque en `intermediate_blocks/`,
  al cumplir un tercio y dos tercios de sus intentos de actualización previstos.
  Al completar el entrenamiento se ensamblan `checkpoint_milestone_01.pt` y
  `checkpoint_milestone_02.pt` con los pesos de los tres bloques en el mismo hito
  y sus embeddings compartidos. Cada archivo registra los pasos por bloque en
  `block_steps`. `last.pt` sigue siendo el checkpoint de reanudación, junto con los
  archivos intermedios que esa ejecución ya haya producido.

En una RTX 2070, con ruido ajustado, 30 capas, longitud 256, batch 8, FP16 y 10
actualizaciones por bloque, el pico de memoria asignada fue de 4,57 GB en modo
intercalado y 3,62 GB en modo secuencial (−21 %), con el mismo rendimiento
(8,5 mil tokens/s). El ahorro procede de los pesos y del estado del optimizador de
los dos bloques inactivos. Los logits del vocabulario y la entrada del denoiser de
longitud `2L` ocupan la misma memoria en ambos modos.
