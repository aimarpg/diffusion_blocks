# Registros de entrenamiento sobre TinyStories

Estos archivos conservan la configuración efectiva, las métricas por paso y la salida de consola de los tres entrenamientos de la prueba F y del entrenamiento previo del codebook compartido por ambas variantes de difusión. Las tres variantes usaron la semilla 42 y el mismo conjunto de 1.799.248 historias únicas de entrenamiento.

| Ejecución | Pasos registrados | Informe | W&B |
| --- | ---: | --- | --- |
| [Baseline autorregresivo](baseline/) | 68.418 | [JSON](baseline/report.json) | [kgvcr43p](https://wandb.ai/trabajo-integrado/diffusion-blocks/runs/kgvcr43p) |
| [Difusión con datos repartidos entre bloques](diffusion-split/) | 68.418 | [JSON](../full_dataset_diffusion/split.json) | [vcj0u82r](https://wandb.ai/trabajo-integrado/diffusion-blocks/runs/vcj0u82r) |
| [Difusión con una época completa por bloque](diffusion-full/) | 205.254 | [JSON](../full_dataset_diffusion/full.json) | [1zpmtkr0](https://wandb.ai/trabajo-integrado/diffusion-blocks/runs/1zpmtkr0) |
| [Codebook entrenado sobre el primer tercio de TinyStories](codebook/) | 22.990 | [JSON](codebook/report.json) | [o5rohj5h](https://wandb.ai/trabajo-integrado/diffusion-blocks/runs/o5rohj5h) |

Cada carpeta contiene `config.json`, `steps.jsonl` y `console.log`. El número de pasos incluye los pasos en que el escalado FP16 omitió la actualización. El campo `updated` de `steps.jsonl` indica si se aplicó.

Los pesos originales se pueden descargar desde las publicaciones [models-v2](https://github.com/aimarpg/diffusion_blocks/releases/tag/models-v2) y [codebook-v1](https://github.com/aimarpg/diffusion_blocks/releases/tag/codebook-v1). La evaluación de generación se resume en [el informe del benchmark](../generation_benchmark_e/summary.md).
