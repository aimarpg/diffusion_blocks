"""Entrenamiento completo con acumulación, orden de datos y checkpoints reanudables."""
from __future__ import annotations

import copy
import json
import math
import platform
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from src.data.text import load_text
from src.models.codebook import apply_codebook
from src.models.factory import construir_modelo
from src.training.probes import evaluate, loss_for
from src.utils.seed import capturar_rng, fijar_seed, generador_datos, restaurar_rng
from src.utils.tracking import abrir_run, registrar


def relative_path(value: str) -> Path:
    """Rechaza rutas absolutas o que escapen del proyecto."""
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Usar rutas relativas dentro del proyecto')
    return path


class BatchStream:
    """Recorre una permutación por época sin reconstruir iteradores al reanudar."""

    def __init__(self, dataset: Any, batch_size: int, seed: int) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = generador_datos(seed)
        self.order = torch.randperm(len(dataset), generator=self.generator)
        self.position = 0
        self.epoch = 0

    def _advance(self) -> torch.Tensor:
        """Índices del siguiente microbatch; abre una época nueva al agotar la anterior."""
        if self.position == len(self.order):
            self.order = torch.randperm(len(self.dataset), generator=self.generator)
            self.position = 0
            self.epoch += 1
        ids = self.order[self.position:self.position + self.batch_size]
        self.position += len(ids)
        return ids

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Devuelve un microbatch; la última tanda de una época puede ser menor."""
        ids = self._advance()
        return tuple(tensor[ids] for tensor in self.dataset.tensors)

    def skip(self) -> None:
        """Avanza un microbatch sin materializarlo (datos asignados a otro bloque)."""
        self._advance()

    def state_dict(self) -> dict:
        """Captura permutación, cursor y generador de la próxima época."""
        return {'order': self.order, 'position': self.position,
                'epoch': self.epoch, 'generator': self.generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        """Restaura un stream del mismo dataset verificado por hash."""
        self.order = state['order'].cpu()
        if len(self.order) != len(self.dataset):
            raise ValueError('Dataset distinto del checkpoint')
        self.position, self.epoch = state['position'], state['epoch']
        self.generator.set_state(state['generator'].cpu())


def take_update(stream: BatchStream, accumulation: int, epoch_mode: bool, materialize: bool = True) -> list:
    """Microbatches de una actualización; en modo época no cruza el final de la época."""
    batches = []
    for _ in range(accumulation):
        batches.append(stream.next() if materialize else stream.skip())
        if epoch_mode and stream.position == len(stream.order):
            break  # Conservar el último batch parcial sin repetir datos de la próxima época.
    return batches


def block_plan(tcfg: dict, blocks: int, steps_per_epoch: int, epochs: int | None) -> dict:
    """Orden de entrenamiento de los bloques y datos que ve cada uno.

    interleaved/split: el bloque k % B entrena con la actualización k (comportamiento original).
    sequential/split: mismas actualizaciones por bloque que interleaved, pero un bloque tras otro.
    sequential/full: cada bloque recorre todos los datos (B veces más actualizaciones).
    """
    schedule = tcfg.get('block_schedule', 'interleaved')
    data = tcfg.get('block_data', 'split')
    if schedule not in ('interleaved', 'sequential') or data not in ('split', 'full'):
        raise ValueError('block_schedule: interleaved|sequential; block_data: split|full')
    if data == 'full' and schedule != 'sequential':
        raise ValueError('block_data full requiere block_schedule sequential')
    if schedule == 'sequential' and blocks < 2:
        raise ValueError('block_schedule sequential solo aplica a diffusion')
    target = steps_per_epoch * epochs if epochs is not None else tcfg['max_steps']
    if data == 'full':
        per_block = steps_per_epoch * epochs if epochs is not None else math.ceil(tcfg['max_steps'] / blocks)
        return {'schedule': schedule, 'data': data, 'phases': blocks, 'data_updates': per_block,
                'total_updates': per_block * blocks, 'lr_horizon': per_block}
    return {'schedule': schedule, 'data': data, 'phases': blocks if schedule == 'sequential' else 1,
            'data_updates': target, 'total_updates': target, 'lr_horizon': math.ceil(target / blocks)}


def learning_rate(cfg: dict, update: int, total: int) -> float:
    """Warmup real y coseno según actualizaciones aplicadas al optimizador activo."""
    warmup = cfg['lr_warmup_updates']
    if update < warmup:
        factor = (update + 1) / warmup
    else:
        progress = min(1.0, (update - warmup) / max(1, total - warmup - 1))
        floor = cfg['min_lr_ratio']
        factor = floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
    return cfg['learning_rate'] * factor


def save_checkpoint(path: Path, state: dict) -> None:
    """Escribe un checkpoint mediante reemplazo atómico."""
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def resume_signature(cfg: dict) -> dict:
    """Conserva el horizonte LR y excluye opciones de presupuesto y registro."""
    result = copy.deepcopy(cfg)
    result.pop('wandb', None)
    result.pop('presupuesto', None)
    result['entrenamiento'].pop('max_train_seconds', None)
    if result['entrenamiento'].get('intermediate_checkpoint_scope', 'run') == 'run':
        result['entrenamiento'].pop('intermediate_checkpoint_scope', None)
        result['entrenamiento'].pop('intermediate_checkpoints', None)
    # Checkpoints anteriores a estas claves usaban el reparto intercalado.
    result['entrenamiento'].setdefault('block_schedule', 'interleaved')
    result['entrenamiento'].setdefault('block_data', 'split')
    return result


def run_full(cfg: dict, resume: Path | None = None, stop_after: int | None = None) -> dict:
    """Entrena y guarda estado exacto; stop_after permite verificar interrupciones en tests."""
    session_start = time.perf_counter()
    output = relative_path(cfg['salida']['directory'])
    if resume is not None and relative_path(str(resume)).resolve() != (output / 'last.pt').resolve():
        raise ValueError('Reanudar desde last.pt en su directorio original; best.pt es para evaluación')
    if resume is None and output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} contiene artefactos; usar --resume o una salida nueva')
    tcfg = cfg['entrenamiento']
    intermediate_count = tcfg.get('intermediate_checkpoints', 0)
    intermediate_scope = tcfg.get('intermediate_checkpoint_scope', 'run')
    if type(intermediate_count) is not int or intermediate_count < 0:
        raise ValueError('intermediate_checkpoints debe ser un entero no negativo')
    if intermediate_scope not in ('run', 'block'):
        raise ValueError('intermediate_checkpoint_scope: run|block')
    if tcfg['initial_loss_scale'] <= 0:
        raise ValueError('initial_loss_scale debe ser positivo')
    if min(tcfg['max_steps'], tcfg['gradient_accumulation_steps'], tcfg['checkpoint_every'],
           cfg['datos']['batch_size'], tcfg['log_every']) < 1:
        raise ValueError('Pasos, batch, acumulación e intervalos deben ser positivos')
    if not 0 <= tcfg['min_lr_ratio'] <= 1 or tcfg['lr_warmup_updates'] < 0:
        raise ValueError('Scheduler inválido')
    epochs = tcfg.get('epochs')
    if epochs is not None and (not isinstance(epochs, int) or epochs < 1):
        raise ValueError('epochs debe ser un entero positivo')
    if tcfg['max_train_seconds'] is None and epochs is None:
        raise ValueError('Sin límite de tiempo se requiere un objetivo epochs')
    if (tcfg['max_train_seconds'] is not None and tcfg['max_train_seconds'] <= 0) or cfg['evaluacion']['max_batches'] < 1 or cfg['evaluacion']['eval_every'] < 0:
        raise ValueError('Presupuesto o evaluación inválidos')
    if cfg['datos']['num_workers'] != 0:
        raise ValueError('El stream reanudable requiere num_workers=0')
    device = torch.device(tcfg['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible')
    if tcfg['precision'] not in ('fp32', 'fp16') or (tcfg['precision'] == 'fp16' and device.type != 'cuda'):
        raise ValueError('FP16 requiere CUDA; CPU usa fp32')
    saved = torch.load(relative_path(str(resume)), map_location='cpu', weights_only=True) if resume else None
    if saved and resume_signature(saved['config']) != resume_signature(cfg):
        raise ValueError('Configuración incompatible con reanudación (incluido max_steps)')
    if saved and saved.get('format') != 'full-v1':
        raise ValueError('Checkpoint sin soporte de reanudación exacta')
    fijar_seed(cfg['experimento']['seed'])
    torch.set_num_threads(tcfg['cpu_threads'])
    train, validation, _, metadata = load_text(cfg)
    steps_per_epoch = math.ceil(math.ceil(len(train.dataset) / cfg['datos']['batch_size']) / tcfg['gradient_accumulation_steps'])
    model = construir_modelo(cfg)
    codebook = apply_codebook(model, cfg, metadata)
    if saved and 'codebook' in saved and saved['codebook'] != codebook:
        raise ValueError('Codebook distinto del checkpoint')
    if codebook:
        print(f"Codebook externo {codebook['path']} sha256={codebook['sha256'][:12]} normalize={codebook['normalize']}", flush=True)
    model = model.to(device)
    groups = [list(block.parameters()) for block in model.blocks] if model.diffusion else [[p for p in model.parameters() if p.requires_grad]]
    plan = block_plan(tcfg, len(groups), steps_per_epoch, epochs)
    sequential = plan['schedule'] == 'sequential'
    target_steps = plan['total_updates']
    intermediate_blocks = intermediate_scope == 'block' and intermediate_count > 0
    if intermediate_blocks and not sequential:
        raise ValueError('Los checkpoints intermedios por bloque requieren block_schedule sequential')
    milestones_by_block = []
    if intermediate_blocks:
        for block in range(len(groups)):
            block_steps = (len(range(block, target_steps, len(groups))) if plan['data'] == 'split'
                           else plan['data_updates'])
            if intermediate_count >= block_steps:
                raise ValueError('intermediate_checkpoints debe ser menor que los pasos de cada bloque')
            milestones_by_block.append({
                math.ceil(block_steps * index / (intermediate_count + 1)): index
                for index in range(1, intermediate_count + 1)
            })
    elif intermediate_count >= target_steps:
        raise ValueError('intermediate_checkpoints debe ser menor que el número de pasos')
    intermediate_steps = {
        math.ceil(target_steps * index / (intermediate_count + 1))
        for index in range(1, 0 if intermediate_blocks else intermediate_count + 1)
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'config.json').open('w' if saved else 'x', encoding='utf-8') as stream:
        json.dump(cfg, stream, indent=2)
    block_snapshots = output / 'intermediate_blocks'
    if intermediate_blocks:
        block_snapshots.mkdir(exist_ok=True)
    print(f"Training windows={len(train.dataset)}; target updates={target_steps}; epochs={epochs}; "
          f"blocks={plan['schedule']}/{plan['data']}", flush=True)
    optimizers = [torch.optim.AdamW(params, lr=tcfg['learning_rate'], betas=tuple(tcfg['betas']), weight_decay=tcfg['weight_decay']) for params in groups]
    scaler = torch.amp.GradScaler('cuda', init_scale=tcfg['initial_loss_scale'], enabled=tcfg['precision'] == 'fp16')
    stream = BatchStream(train.dataset, cfg['datos']['batch_size'], cfg['experimento']['seed'])
    counts, token_counts = [0] * len(groups), [0] * len(groups)
    step = skipped = 0
    # phase: bloque en entrenamiento (sequential); cursor: actualizaciones del stream consumidas en la fase.
    phase = cursor = 0
    phase_start = 0.0
    phase_epochs: list[float] = []
    elapsed = 0.0
    curve: list[dict] = []
    initial: dict = {}
    best_score: float | list[float] = [float('inf')] * len(groups) if sequential else float('inf')
    best_blocks: dict[int, dict] = {}
    profile = {'seconds': 0.0, 'tokens': 0, 'updates': 0}
    run = abrir_run(cfg)
    try:
        if saved:
            if saved['metadata'] != metadata:
                raise ValueError('Cache de datos distinto del checkpoint')
            model.load_state_dict(saved['model'])
            for optimizer, state in zip(optimizers, saved['optimizers'], strict=True):
                optimizer.load_state_dict(state)
            scaler.load_state_dict(saved['scaler'])
            stream.load_state_dict(saved['stream'])
            counts, token_counts = saved['updates'], saved['tokens_per_block']
            step, skipped, elapsed = saved['step'], saved['skipped'], saved['elapsed_seconds']
            phase, cursor = saved.get('phase', 0), saved.get('cursor', saved['step'])
            phase_start, phase_epochs = saved.get('phase_start', 0.0), saved.get('phase_epochs', [])
            curve, initial, best_score, profile = saved['curve'], saved['initial'], saved['best_score'], saved['profile']
            expected_gpu = saved['environment']['gpu']
            actual_gpu = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
            if saved['environment']['torch'] != str(torch.__version__) or expected_gpu != actual_gpu:
                raise ValueError('Reanudar exactamente requiere la misma versión de PyTorch y GPU')
            restaurar_rng(saved['rng'])
            if sequential and (output / 'best.pt').exists():
                stored = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)['model']
                for block in (b for b in range(len(groups)) if math.isfinite(best_score[b])):
                    prefix = f'blocks.{block}.'
                    best_blocks[block] = {k[len(prefix):]: v for k, v in stored.items() if k.startswith(prefix)}
        else:
            initial = evaluate(model, validation, cfg, device)
            registrar(run, {f'initial/{k}': v for k, v in initial.items()}, 0)
        environment = {'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                       'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
        def place(active: int | None) -> None:
            """Sequential: en el dispositivo solo el bloque activo y su AdamW; None sube todos los pesos para evaluar."""
            cpu = torch.device('cpu')
            for index, (block, optimizer) in enumerate(zip(model.blocks, optimizers, strict=True)):
                block.to(device if active is None or index == active else cpu)
                for state in optimizer.state.values():
                    for key, value in state.items():
                        if torch.is_tensor(value) and key != 'step':  # AdamW guarda step en CPU.
                            state[key] = value.to(device if index == active else cpu)
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        if sequential and phase < plan['phases']:
            place(phase)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        setup_seconds = started - session_start
        # El checkpoint es la fuente de verdad si hubo un fallo después de escribir el log.
        log_path = output / 'steps.jsonl'
        if saved and log_path.exists():
            lines = log_path.read_text().splitlines()
            committed = []
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if index != len(lines) - 1:
                        raise
                    break
                if row['step'] <= step:
                    committed.append(line)
            log_path.write_text(''.join(line + '\n' for line in committed))
        (output / 'failure.json').unlink(missing_ok=True)

        def checkpoint() -> dict:
            return {'format': 'full-v1', 'config': cfg, 'model': model.state_dict(),
                    'optimizers': [opt.state_dict() for opt in optimizers], 'scaler': scaler.state_dict(),
                    'stream': stream.state_dict(), 'rng': capturar_rng(), 'metadata': metadata, 'codebook': codebook,
                    'step': step, 'updates': counts, 'tokens_per_block': token_counts,
                    'phase': phase, 'cursor': cursor, 'phase_start': phase_start, 'phase_epochs': phase_epochs,
                    'skipped': skipped, 'elapsed_seconds': elapsed + time.perf_counter() - started,
                    'curve': curve, 'initial': initial, 'best_score': best_score,
                    'profile': profile, 'environment': environment}

        def best_checkpoint() -> dict:
            """Sequential: cada bloque con sus mejores pesos de validación (los que no tienen, los actuales)."""
            state = checkpoint()
            for block, weights in best_blocks.items():
                state['model'].update({f'blocks.{block}.{k}': v for k, v in weights.items()})
            return state

        def validate(final: bool = False) -> dict:
            nonlocal best_score
            blocks = [phase] if sequential and not final else None
            metrics = evaluate(model, validation, cfg, device, blocks)
            curve.append({'step': step, **({'phase': phase} if blocks else {}), **metrics})
            registrar(run, {f'validation/{k}': v for k, v in metrics.items()}, step)
            if sequential:
                score = metrics.get(f'loss_block_{phase}') if not final else None
                if score is not None and score < best_score[phase]:
                    best_score[phase] = score
                    best_blocks[phase] = {k: v.detach().cpu().clone() for k, v in model.blocks[phase].state_dict().items()}
                    save_checkpoint(output / 'best.pt', best_checkpoint())
                return metrics
            score = metrics['loss_sigma_max'] if model.diffusion else metrics['loss']
            if score < best_score:
                best_score = score
                save_checkpoint(output / 'best.pt', checkpoint())
            return metrics

        if not saved:
            save_checkpoint(output / 'last.pt', checkpoint())
        with (output / 'steps.jsonl').open('a', encoding='utf-8') as log:
            while phase < plan['phases']:
                if stop_after is not None and step >= stop_after:
                    break
                now = elapsed + time.perf_counter() - started
                limit = tcfg['max_train_seconds']
                # Sequential reparte el límite de tiempo a partes iguales entre fases.
                out_of_time = limit is not None and (now - phase_start >= limit / plan['phases'] if sequential else now >= limit)
                if cursor >= plan['data_updates'] or out_of_time:
                    if not sequential:
                        break
                    if not curve or curve[-1]['step'] != step or curve[-1].get('phase') != phase:
                        validate()  # Toda fase termina con su validación: fija el mejor estado del bloque.
                    phase_epochs.append(stream.epoch + stream.position / len(stream.order))
                    print(f'Fin de fase: bloque {phase}; actualizaciones {counts[phase]}', flush=True)
                    phase += 1
                    cursor = 0
                    phase_start = elapsed + time.perf_counter() - started
                    stream = BatchStream(train.dataset, cfg['datos']['batch_size'], cfg['experimento']['seed'])
                    if phase < plan['phases']:
                        place(phase)
                    save_checkpoint(output / 'last.pt', checkpoint())
                    continue
                block = phase if sequential else cursor % len(groups)
                epoch_mode = epochs is not None
                if sequential and plan['data'] == 'split' and cursor % len(groups) != phase:
                    take_update(stream, tcfg['gradient_accumulation_steps'], epoch_mode, materialize=False)
                    cursor += 1
                    continue
                optimizer = optimizers[block]
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                lr = learning_rate(tcfg, counts[block], plan['lr_horizon'])
                for group in optimizer.param_groups:
                    group['lr'] = lr
                batches = take_update(stream, tcfg['gradient_accumulation_steps'], epoch_mode)
                cursor += 1
                # Peso por token, incluyendo microbatches parciales y padding.
                n = sum(int((valid[:, :-1] if model.diffusion else valid[:, 1:]).sum()) for _, valid in batches)
                if not n:
                    raise ValueError('Actualización sin tokens válidos')
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                tick = time.perf_counter()
                model.train()
                aggregate = 0.0
                for tokens, valid in batches:
                    context = torch.autocast('cuda', dtype=torch.float16) if scaler.is_enabled() else nullcontext()
                    with context:
                        loss, count = loss_for(model, tokens.to(device), valid.to(device), block, cfg)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Pérdida no finita')
                    scaler.scale(loss * (count / n)).backward()
                    aggregate += float(loss.detach()) * count / n
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(groups[block], tcfg['gradient_clip'])
                if not torch.isfinite(norm) and not scaler.is_enabled():
                    raise FloatingPointError('Gradiente no finito')
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= old_scale
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                seconds = time.perf_counter() - tick
                if updated:
                    counts[block] += 1
                    token_counts[block] += n
                else:
                    skipped += 1
                step += 1
                if step > tcfg['profile_warmup_steps']:
                    profile['seconds'] += seconds
                    profile['tokens'] += n
                    profile['updates'] += 1
                row = {'step': step, 'block': block, 'phase': phase, 'loss': aggregate, 'lr': lr,
                       'gradient_norm': float(norm) if torch.isfinite(norm) else None,
                       'updated': updated, 'tokens': n, 'seconds': seconds, 'epoch': stream.epoch}
                log.write(json.dumps(row) + '\n')
                log.flush()
                registrar(run, {f'train/block_{block}/{k}': v for k, v in row.items()}, step)
                if step % tcfg['log_every'] == 0:
                    print(f'step={step} block={block} loss={aggregate:.4f} lr={lr:.3g}', flush=True)
                if cfg['evaluacion']['eval_every'] and step % cfg['evaluacion']['eval_every'] == 0:
                    validate()
                if intermediate_blocks:
                    # El cursor incluye los lotes de otros bloques en modo split.
                    local_step = math.ceil(cursor / len(groups)) if plan['data'] == 'split' else cursor
                    milestone = milestones_by_block[block].get(local_step)
                    if milestone is not None:
                        save_checkpoint(block_snapshots / f'block_{block}_milestone_{milestone:02d}.pt', {
                            'format': 'block-v1', 'block': block, 'local_step': local_step,
                            'model': model.blocks[block].state_dict(),
                        })
                if step in intermediate_steps:
                    save_checkpoint(output / f'checkpoint_step_{step:06d}.pt', {
                        'format': 'model-v1', 'config': cfg, 'model': model.state_dict(),
                        'metadata': metadata, 'step': step,
                    })
                if step % tcfg['checkpoint_every'] == 0:
                    save_checkpoint(output / 'last.pt', checkpoint())
        # Guardar antes y después: evaluación restaura RNG y un fallo no pierde el entrenamiento.
        save_checkpoint(output / 'last.pt', checkpoint())
        training_peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
        if sequential:
            if phase < plan['phases']:
                final = None  # Interrumpido (stop_after): la evaluación final llega al terminar todas las fases.
            else:
                if intermediate_blocks and step == target_steps:
                    for milestone in range(1, intermediate_count + 1):
                        weights = model.state_dict()
                        block_steps = []
                        for block in range(len(groups)):
                            snapshot = torch.load(block_snapshots / f'block_{block}_milestone_{milestone:02d}.pt',
                                                  map_location='cpu', weights_only=True)
                            block_steps.append(snapshot['local_step'])
                            weights.update({f'blocks.{block}.{name}': value
                                            for name, value in snapshot['model'].items()})
                        save_checkpoint(output / f'checkpoint_milestone_{milestone:02d}.pt', {
                            'format': 'model-v1', 'config': cfg, 'model': weights, 'metadata': metadata,
                            'step': sum(block_steps), 'block_steps': block_steps, 'codebook': codebook,
                        })
                place(None)
                final = validate(final=True)
                save_checkpoint(output / 'best.pt', best_checkpoint())
        else:
            final = validate() if not curve or curve[-1]['step'] != step else {k: v for k, v in curve[-1].items() if k != 'step'}
        save_checkpoint(output / 'last.pt', checkpoint())
        report = {'config': cfg, 'environment': environment, 'data': metadata, 'codebook': codebook,
                  'step': step, 'completed_steps': step >= target_steps,
                  'target_steps': target_steps, 'training_windows': len(train.dataset),
                  'block_schedule': plan['schedule'], 'block_data': plan['data'],
                  'epochs_completed': phase_epochs if sequential else stream.epoch + stream.position / len(stream.order),
                  'updates_per_block': counts, 'tokens_per_block': token_counts, 'skipped_updates': skipped,
                  'initial': initial, 'validation': final, 'validation_curve': curve,
                  'elapsed_seconds': elapsed + time.perf_counter() - started,
                  'session_setup_seconds': setup_seconds,
                  'session_pipeline_seconds': time.perf_counter() - session_start,
                  'training_tokens_per_second': profile['tokens'] / profile['seconds'] if profile['seconds'] else None,
                  'profile': profile,
                  'training_peak_allocated_bytes': training_peak,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else 0,
                  'parameters_total': sum(p.numel() for p in model.parameters()),
                  'parameters_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
                  'inactive_blocks': [b for b in range(len(groups)) if initial[f'loss_block_{b}'] == 0],
                  'budget_met': (setup_seconds + elapsed + time.perf_counter() - started < cfg['presupuesto']['total_seconds']) if cfg['presupuesto']['total_seconds'] is not None else None}
        (output / 'report.json').write_text(json.dumps(report, indent=2))
        registrar(run, {'result/step': step, 'result/elapsed_seconds': report['elapsed_seconds'],
                        'profile/peak_allocated_bytes': report['peak_allocated_bytes'],
                        'profile/peak_reserved_bytes': report['peak_reserved_bytes'],
                        'profile/tokens_per_second': report['training_tokens_per_second'],
                        'profile/updates_per_block': counts, 'profile/tokens_per_block': token_counts,
                        'profile/skipped_updates': skipped, 'checks/budget_met': report['budget_met']}, step)
        print(f"Saved {output}/last.pt; steps={step}; updates={counts}", flush=True)
        return report
    except Exception as error:
        (output / 'failure.json').write_text(json.dumps({'type': type(error).__name__, 'message': str(error)}))
        raise
    finally:
        if run is not None:
            run.finish()
