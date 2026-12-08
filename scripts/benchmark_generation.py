#!/usr/bin/env python3
"""Benchmark automático de calidad de generación: baseline frente a diffusion.

    python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_d.yaml
    python scripts/benchmark_generation.py --config configs/evaluacion/benchmark_generation_d.yaml --resume

Cada sistema (checkpoint + modo de muestreo) continúa los mismos prompts del test reservado:
- gen_ppl: perplejidad de la continuación (dado el prompt) según un juez externo congelado.
  Mide fluidez, pero premia la repetición: se lee junto a la diversidad.
- mauve: distancia entre la distribución de textos generados y la de continuaciones humanas
  (Pillutla et al., 2021); castiga tanto el texto malo como el poco variado. 1 = indistinguible.
- entropy, distinct_n, repetition_4gram: diversidad y degeneración repetitiva.
- seed_duplicates: fracción de prompts con la misma continuación con dos seeds distintas.
La continuación humana del test es la referencia. IC al 95 % por bootstrap sobre prompts;
las comparaciones de Gen PPL son pareadas. El baseline se barre en temperatura para ver
su frontera calidad/diversidad; diffusion es un único punto.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_full import repetition, validate_external_test_cache  # noqa: E402
from src.models.factory import construir_modelo  # noqa: E402
from src.training.full import relative_path  # noqa: E402
from src.utils.seed import generador_datos, seed_temporal  # noqa: E402

HUMAN = 'human_reference'


def system_list(settings: dict) -> list[dict]:
    """Sistemas derivados de models × modos de muestreo, en orden estable.

    Cada grupo da un checkpoint por método, o {épocas de datos por parámetro: checkpoint}
    para seguir el entrenamiento; cualquiera de los dos métodos puede faltar.
    """
    systems = []
    for codebook, paths in settings['models'].items():
        for method in ('baseline', 'diffusion'):
            if method not in paths:
                continue
            checkpoints = paths[method] if isinstance(paths[method], dict) else {None: paths[method]}
            for epochs, checkpoint in checkpoints.items():
                tag = codebook if epochs is None else f'{codebook}_ep{epochs:g}'
                common = {'codebook': codebook, 'method': method, 'checkpoint': checkpoint, 'epochs': epochs}
                if method == 'diffusion':
                    systems.append({'name': f'diffusion_{tag}', 'temperature': 0.0, **common})
                    continue
                for temperature in settings['baseline_temperatures']:
                    label = 'greedy' if temperature == 0 else f't{temperature:g}'
                    systems.append({'name': f'baseline_{tag}_{label}', 'temperature': float(temperature), **common})
    return systems


def comparison_list(systems: list[dict]) -> list[tuple[str, str]]:
    """Diffusion frente a cada baseline del mismo grupo o con las mismas épocas de datos,
    y frente al primer diffusion con sus mismas épocas (entre codebooks en D)."""
    pairs = []
    diffusion = [s for s in systems if s['method'] == 'diffusion']
    for d in diffusion:
        pairs += [(d['name'], s['name']) for s in systems if s['method'] == 'baseline' and (
            s['codebook'] == d['codebook'] or (d['epochs'] is not None and s['epochs'] == d['epochs']))]
    for d in diffusion:
        first = next(s for s in diffusion if s['epochs'] == d['epochs'])
        if first is not d:
            pairs.append((d['name'], first['name']))
    return pairs


def visible(ids: list[int], eos: int) -> tuple[list[int], bool]:
    """Corta en el primer EOS; devuelve tokens visibles y si terminó."""
    return (ids[:ids.index(eos)], True) if eos in ids else (ids, False)


def unigram_entropy(ids: list[int]) -> float:
    """Entropía (nats) de la distribución de tokens de una muestra."""
    if not ids:
        return 0.0
    total = len(ids)
    return -sum(c / total * math.log(c / total) for c in Counter(ids).values())


def distinct(samples: list[list[int]], n: int) -> float:
    """n-gramas únicos / totales sobre un conjunto de muestras."""
    grams = [tuple(s[i:i + n]) for s in samples for i in range(len(s) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def generate_rows(model: torch.nn.Module, prompts: list[list[int]], seed: int, temperature: float,
                  max_new: int, batch_size: int, device: torch.device) -> list[dict]:
    """Genera max_new tokens por prompt con una seed, por lotes; reproducible con la configuración."""
    rows = []
    with seed_temporal(seed):
        for start in range(0, len(prompts), batch_size):
            batch = torch.tensor(prompts[start:start + batch_size], device=device)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            tick = time.perf_counter()
            out = model.generate(batch, max_new, temperature=temperature)[:, batch.size(1):].tolist()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            seconds = (time.perf_counter() - tick) / len(out)
            rows += [{'prompt_id': start + i, 'seed': seed, 'token_ids': ids, 'seconds': seconds} for i, ids in enumerate(out)]
    return rows


@torch.no_grad()
def judge_pass(pairs: list[tuple[str, str]], judge: torch.nn.Module, tokenizer, device: torch.device,
               batch_size: int) -> tuple[list[tuple[float, int]], torch.Tensor]:
    """NLL de cada continuación dado su prompt y característica MAUVE (último estado oculto)."""
    encoded = []
    for prompt, continuation in pairs:
        head = [tokenizer.bos_token_id] + tokenizer.encode(prompt)
        encoded.append((head + tokenizer.encode(continuation), len(head)))
    scores, features = [], []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start:start + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), tokenizer.eos_token_id, device=device)
        attention = torch.zeros_like(ids)
        for row, (tokens, _) in enumerate(chunk):
            ids[row, :len(tokens)] = torch.tensor(tokens, device=device)
            attention[row, :len(tokens)] = 1
        result = judge(input_ids=ids, attention_mask=attention, output_hidden_states=True)
        nll = F.cross_entropy(result.logits.float()[:, :-1].transpose(1, 2), ids[:, 1:], reduction='none')
        position = torch.arange(1, width, device=device)
        last = result.hidden_states[-1]
        for row, (tokens, head) in enumerate(chunk):
            mask = (position >= head) & (position < len(tokens))
            scores.append((float(nll[row][mask].sum()), int(mask.sum())))
            features.append(last[row, len(tokens) - 1].float().cpu())
    return scores, torch.stack(features)


def log_ppl(table: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
    """log Gen PPL agregada por tokens; con índices [R, P] devuelve R réplicas bootstrap."""
    if index is None:
        return table[:, 0].sum() / table[:, 1].sum()
    picked = table[index]
    return picked[..., 0].sum(-1) / picked[..., 1].sum(-1)


def diversity_metrics(main: list[dict], extra: list[dict]) -> dict:
    """Métricas sin juez sobre la muestra principal; seed_duplicates con la segunda seed."""
    shown = [r['visible'] for r in main]
    pairs = {r['prompt_id']: r['visible'] for r in extra}
    duplicates = [main[pid]['visible'] == ids for pid, ids in pairs.items()]
    return {
        'samples': len(main),
        'entropy': sum(unigram_entropy(s) for s in shown) / len(shown),
        'distinct_1': distinct(shown, 1), 'distinct_2': distinct(shown, 2), 'distinct_3': distinct(shown, 3),
        'repetition_4gram': sum(repetition(s, 4) for s in shown) / len(shown),
        'seed_duplicates': sum(duplicates) / len(duplicates) if duplicates else None,
        'mean_length': sum(len(s) for s in shown) / len(shown),
        'eos_rate': sum(r['ended'] for r in main) / len(main),
        'empty_fraction': sum(not s for s in shown) / len(shown),
        'seconds_per_sample': sum(r.get('seconds', 0.0) for r in main) / len(main),
    }


def comparable(settings: dict) -> dict:
    """Configuración sin parámetros que no afectan a los resultados (tamaño de lote del juez)."""
    copy = json.loads(json.dumps(settings))
    copy['judge'].pop('batch_size', None)
    return copy


def run(settings: dict, resume: bool) -> dict:
    """Genera todos los sistemas, los puntúa con el juez y MAUVE y escribe resumen e informes."""
    output = relative_path(settings['output'])
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError('La salida ya contiene resultados; usar --resume')
        if comparable(json.loads((output / 'config.json').read_text())) != comparable(settings):
            raise ValueError('La configuración difiere de la guardada')
    systems = system_list(settings)
    device = torch.device(settings['device'])
    torch.set_num_threads(settings['cpu_threads'])
    root = relative_path(settings['data_path'])
    manifest = json.loads((root / 'manifest.json').read_text())
    eos = manifest['eos_id']
    stories = json.loads((root / 'test.json').read_text())
    # Primeras historias con longitud suficiente: sin selección por calidad.
    chosen = [s for s in stories if len(s) > settings['prompt_tokens']][:settings['prompt_count']]
    if len(chosen) != settings['prompt_count'] or settings['diversity']['prompts'] > settings['prompt_count']:
        raise ValueError('No hay suficientes historias de test')
    prompts = [s[:settings['prompt_tokens']] for s in chosen]
    (output / 'generations').mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(settings, indent=2))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)

    main: dict[str, list[dict]] = {}
    extra: dict[str, list[dict]] = {}
    human = []
    for index, story in enumerate(chosen):
        shown, ended = visible(story[settings['prompt_tokens']:settings['prompt_tokens'] + settings['max_new_tokens']], eos)
        human.append({'prompt_id': index, 'seed': None, 'visible': shown, 'ended': ended})
    main[HUMAN], extra[HUMAN] = human, []
    checked = set()
    for system in systems:
        path = output / 'generations' / f"{system['name']}.jsonl"
        if resume and path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            print(f"{system['name']}: reutilizado", flush=True)
        else:
            checkpoint = relative_path(system['checkpoint'])
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if saved['config']['modelo']['method'] != system['method']:
                raise ValueError(f"{checkpoint} no es un modelo {system['method']}")
            if checkpoint not in checked:
                validate_external_test_cache(saved['metadata'], manifest, root)
                checked.add(checkpoint)
            cfg = saved['config']
            cfg['modelo']['noise'].update(steps_per_block=settings['diffusion']['steps_per_block'], clamp=settings['diffusion']['clamp'])
            model = construir_modelo(cfg)
            model.load_state_dict(saved['model'])
            model = model.to(device).eval()
            del saved
            print(f"{system['name']}: generando", flush=True)
            args = (system['temperature'], settings['max_new_tokens'], settings['generation_batch_size'], device)
            rows = generate_rows(model, prompts, settings['seed'], *args)
            for row in rows:
                row['role'] = 'main'
            # Greedy es determinista: una segunda seed no aporta nada.
            if system['method'] == 'diffusion' or system['temperature'] > 0:
                more = generate_rows(model, prompts[:settings['diversity']['prompts']], settings['diversity']['seed'], *args)
                for row in more:
                    row['role'] = 'diversity'
                rows += more
            for row in rows:
                row['visible'], row['ended'] = visible(row['token_ids'], eos)
                row['continuation'] = tokenizer.decode(row['visible'])
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        main[system['name']] = [r for r in rows if r['role'] == 'main']
        extra[system['name']] = [r for r in rows if r['role'] == 'diversity']

    from transformers import AutoModelForCausalLM, AutoTokenizer as JudgeTokenizer
    jcfg = settings['judge']
    judge_tokenizer = JudgeTokenizer.from_pretrained(jcfg['model_id'], revision=jcfg['revision'])
    judge = AutoModelForCausalLM.from_pretrained(jcfg['model_id'], revision=jcfg['revision'], torch_dtype=torch.float32).to(device).eval()
    prompt_text = [tokenizer.decode(p) for p in prompts]
    tables, features, summaries = {}, {}, []
    for name, rows in main.items():
        pairs = [(prompt_text[r['prompt_id']], tokenizer.decode(r['visible'])) for r in rows]
        scores, features[name] = judge_pass(pairs, judge, judge_tokenizer, device, jcfg['batch_size'])
        tables[name] = torch.tensor(scores, dtype=torch.float64)
        meta = next((s for s in systems if s['name'] == name), {'codebook': None, 'method': 'human', 'temperature': None, 'epochs': None})
        summaries.append({'system': name, 'codebook': meta['codebook'], 'method': meta['method'],
                          'temperature': meta['temperature'], 'epochs': meta['epochs'], **diversity_metrics(rows, extra[name])})
        print(f'{name}: juez', flush=True)
    del judge
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    import mauve
    mcfg = settings['mauve']
    for summary in summaries:
        if summary['system'] == HUMAN:
            summary['mauve'] = None
            continue
        result = mauve.compute_mauve(p_features=features[summary['system']].numpy(), q_features=features[HUMAN].numpy(),
                                     mauve_scaling_factor=mcfg['scaling_factor'], kmeans_explained_var=mcfg['kmeans_explained_var'],
                                     seed=mcfg['seed'], verbose=False)
        summary['mauve'] = float(result.mauve)
        print(f"{summary['system']}: MAUVE {summary['mauve']:.3f}", flush=True)

    index = torch.randint(settings['prompt_count'], (settings['bootstrap']['resamples'], settings['prompt_count']),
                          generator=generador_datos(settings['bootstrap']['seed']))
    for summary in summaries:
        table = tables[summary['system']]
        replicas = log_ppl(table, index)
        summary['gen_ppl'] = math.exp(float(log_ppl(table)))
        summary['gen_ppl_ci95'] = [math.exp(float(replicas.quantile(.025))), math.exp(float(replicas.quantile(.975)))]
    comparisons = []
    for a, b in comparison_list(systems):
        diff = log_ppl(tables[a], index) - log_ppl(tables[b], index)
        point = float(log_ppl(tables[a]) - log_ppl(tables[b]))
        comparisons.append({'a': a, 'b': b, 'gen_ppl_ratio': math.exp(point),
                            'ci95': [math.exp(float(diff.quantile(.025))), math.exp(float(diff.quantile(.975)))],
                            'p_a_lower': float((diff < 0).double().mean())})
    result = {'systems': summaries, 'comparisons': comparisons}
    (output / 'summary.json').write_text(json.dumps(result, indent=2))
    (output / 'human_reference.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in human))
    write_reports(output, settings)
    return result


def _optional(value: float | None) -> str:
    """Formatea una métrica opcional para la tabla."""
    return '—' if value is None else f'{value:.2f}'


def write_reports(output: Path, settings: dict) -> None:
    """Tabla markdown, muestras emparejadas y figura a partir de summary.json y generaciones."""
    result = json.loads((output / 'summary.json').read_text())
    head = ('| Sistema | Gen PPL (IC95) | MAUVE | Entropía | distinct-3 | rep-4 | dup. seeds | long. | EOS |\n'
            '|---|---|---|---|---|---|---|---|---|\n')
    body = ''.join(
        f"| {s['system']} | {s['gen_ppl']:.1f} ({s['gen_ppl_ci95'][0]:.1f}–{s['gen_ppl_ci95'][1]:.1f}) | {_optional(s['mauve'])} | "
        f"{s['entropy']:.2f} | {s['distinct_3']:.3f} | {s['repetition_4gram']:.3f} | {_optional(s['seed_duplicates'])} | "
        f"{s['mean_length']:.0f} | {s['eos_rate']:.2f} |\n" for s in result['systems'])
    comp = '| A | B | Gen PPL A/B (IC95) | P(A menor) |\n|---|---|---|---|\n' + ''.join(
        f"| {c['a']} | {c['b']} | {c['gen_ppl_ratio']:.3f} ({c['ci95'][0]:.3f}–{c['ci95'][1]:.3f}) | {c['p_a_lower']:.3f} |\n"
        for c in result['comparisons'])
    labels = {group: paths.get('label', f'codebook {group}') for group, paths in settings['models'].items()}
    progress = any(s.get('epochs') is not None for s in result['systems'])
    text = (f"# Benchmark de generación\n\nJuez y características MAUVE: {settings['judge']['model_id']}@{settings['judge']['revision'][:8]}. "
            f"{settings['prompt_count']} prompts de test, {settings['prompt_tokens']} tokens de prompt, {settings['max_new_tokens']} nuevos. "
            f"Referencia: {HUMAN}. Gen PPL baja es mejor solo si la diversidad se mantiene cerca de la humana.\n\n"
            f"![frontera](frontier.png)\n\n" + ('![progreso](progress.png)\n\n' if progress else '') +
            f"{head}{body}\n## Comparaciones pareadas de Gen PPL\n\n{comp}")
    (output / 'summary.md').write_text(text, encoding='utf-8')
    lines = []
    files = sorted((output / 'generations').glob('*.jsonl'))
    human = [json.loads(line) for line in (output / 'human_reference.jsonl').read_text().splitlines()]
    generated = {f.stem: [json.loads(line) for line in f.read_text().splitlines()] for f in files}
    prompts = json.loads((relative_path(settings['data_path']) / 'test.json').read_text())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(relative_path(settings['data_path']) / 'tokenizer', local_files_only=True)
    chosen = [s for s in prompts if len(s) > settings['prompt_tokens']]
    for prompt_id in range(10):
        lines.append(f"## Prompt {prompt_id}\n\n> {tokenizer.decode(chosen[prompt_id][:settings['prompt_tokens']])}\n")
        lines.append(f"**{HUMAN}**: {tokenizer.decode(human[prompt_id]['visible'])}\n")
        for name, rows in generated.items():
            row = next(r for r in rows if r['prompt_id'] == prompt_id and r['role'] == 'main')
            lines.append(f"**{name}**: {row['continuation']}\n")
    (output / 'samples.md').write_text('\n'.join(lines), encoding='utf-8')
    plot_frontier(result, output / 'frontier.png', labels)
    if progress:
        plot_progress(result, output / 'progress.png', labels)


SERIES = ['#257de0', '#f47230', '#00b894']  # paleta categórica validada (orden fijo por codebook)
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'


def _style(ax) -> None:
    """Rejilla y ejes recesivos comunes a las figuras."""
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)


def plot_frontier(result: dict, path: Path, labels: dict[str, str]) -> None:
    """Frontera calidad/diversidad: barrido de temperatura del baseline frente a diffusion.

    Con checkpoints intermedios, cada grupo se representa por su checkpoint final.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    systems = result['systems']
    codebooks = list(dict.fromkeys(s['codebook'] for s in systems if s['codebook']))
    if len(codebooks) > len(SERIES):
        raise ValueError(f'La figura admite como mucho {len(SERIES)} grupos')
    final = {cb: max(s.get('epochs') or 0 for s in systems if s['codebook'] == cb) for cb in codebooks}
    shown = [s for s in systems if s['codebook'] and (s.get('epochs') or 0) == final[s['codebook']]]
    human = next(s for s in systems if s['system'] == HUMAN)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    panels = [('entropy', 'Entropía unigrama por muestra (nats) — humano ≈ referencia'),
              ('mauve', 'MAUVE frente a texto humano (más es mejor)')]
    for ax, (key, xlabel) in zip(axes, panels):
        labelled = False
        for color, codebook in zip(SERIES, codebooks):
            sweep = sorted((s for s in shown if s['codebook'] == codebook and s['method'] == 'baseline'), key=lambda s: s['temperature'])
            ax.plot([s[key] for s in sweep], [s['gen_ppl'] for s in sweep], color=color, lw=2, marker='o', ms=7,
                    markeredgecolor='white', markeredgewidth=1.5, zorder=2)
            # Etiquetas de temperatura en una sola serie: todas recorren T en el mismo orden.
            if sweep and not labelled:
                labelled = True
                for s in sweep:
                    label = 'greedy' if s['temperature'] == 0 else f"T={s['temperature']:g}"
                    ax.annotate(label, (s[key], s['gen_ppl']), textcoords='offset points', xytext=(-8, 6), ha='right', fontsize=8, color=TEXT_2)
            for d in (s for s in shown if s['codebook'] == codebook and s['method'] == 'diffusion'):
                ax.plot([d[key]], [d['gen_ppl']], marker='D', ms=10, color=color, markeredgecolor='white', markeredgewidth=2, zorder=3)
        if key == 'entropy':
            ax.plot([human[key]], [human['gen_ppl']], marker='*', ms=16, color=TEXT, markeredgecolor='white', zorder=4)
            ax.annotate('humano', (human[key], human['gen_ppl']), textcoords='offset points', xytext=(8, 4), fontsize=9, color=TEXT)
        else:
            ax.axhline(human['gen_ppl'], color=TEXT_2, lw=1, ls='--', zorder=1)
            ax.annotate('Gen PPL humana', (ax.get_xlim()[0], human['gen_ppl']), textcoords='offset points', xytext=(4, 4), fontsize=8, color=TEXT_2)
        ax.set_yscale('log')
        ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
        _style(ax)
    axes[0].set_ylabel('Gen PPL según GPT-2 Large (log, menos es más fluido)', color=TEXT, fontsize=9)
    handles = [Line2D([], [], color=c, lw=2, label=labels[cb]) for c, cb in zip(SERIES, codebooks)]
    handles += [Line2D([], [], color=TEXT_2, marker='o', lw=2, label='baseline (barrido de T)'),
                Line2D([], [], color=TEXT_2, marker='D', lw=0, ms=8, label='diffusion'),
                Line2D([], [], color=TEXT, marker='*', lw=0, ms=12, label='humano')]
    fig.suptitle('Calidad frente a diversidad: diffusion respecto a la frontera del baseline', color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=8, labelcolor=TEXT)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_progress(result: dict, path: Path, labels: dict[str, str]) -> None:
    """Gen PPL y MAUVE frente a las épocas de datos que vio cada parámetro.

    Una línea por grupo diffusion y una por temperatura del baseline (más clara cuanto más alta T).
    """
    from fractions import Fraction

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    systems = [s for s in result['systems'] if s.get('epochs') is not None]
    codebooks = list(dict.fromkeys(s['codebook'] for s in systems))
    if len(codebooks) > len(SERIES):
        raise ValueError(f'La figura admite como mucho {len(SERIES)} grupos')
    temperatures = sorted({s['temperature'] for s in systems if s['method'] == 'baseline'})
    human = next(s for s in result['systems'] if s['system'] == HUMAN)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    panels = [('gen_ppl', 'Gen PPL según GPT-2 Large (log, menos es más fluido)'),
              ('mauve', 'MAUVE frente a texto humano (más es mejor)')]
    for ax, (key, ylabel) in zip(axes, panels):
        for color, codebook in zip(SERIES, codebooks):
            mine = [s for s in systems if s['codebook'] == codebook]
            lines = [(None, [s for s in mine if s['method'] == 'diffusion'])]
            lines += [(t, [s for s in mine if s['method'] == 'baseline' and s['temperature'] == t]) for t in temperatures]
            for temperature, points in lines:
                if not points:
                    continue
                points.sort(key=lambda s: s['epochs'])
                alpha = 1.0 if temperature is None else 1.0 - 0.22 * temperatures.index(temperature)
                ax.plot([s['epochs'] for s in points], [s[key] for s in points], color=color, alpha=alpha, lw=2,
                        marker='o' if temperature is not None else 'D', ms=8, markeredgecolor='white',
                        markeredgewidth=1.5, zorder=3 if temperature is None else 2)
                if temperature is not None:
                    label = 'greedy' if temperature == 0 else f'T={temperature:g}'
                    ax.annotate(label, (points[-1]['epochs'], points[-1][key]), textcoords='offset points',
                                xytext=(8, 0), va='center', fontsize=8, color=TEXT_2)
        if key == 'gen_ppl':
            ax.set_yscale('log')
            ax.axhline(human['gen_ppl'], color=TEXT_2, lw=1, ls='--', zorder=1)
            ax.annotate('Gen PPL humana', (min(s['epochs'] for s in systems), human['gen_ppl']), textcoords='offset points',
                        xytext=(0, 4), fontsize=8, color=TEXT_2)
        else:
            ax.set_ylim(0, 1.02)
        ax.set_xscale('log')
        ticks = sorted({s['epochs'] for s in systems})
        ax.set_xticks(ticks, [str(Fraction(t).limit_denominator(9)) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] / 1.25, ticks[-1] * 1.6)  # margen derecho para las etiquetas de temperatura
        ax.set_xlabel('Épocas de datos vistas por cada parámetro (log)', color=TEXT, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
        _style(ax)
    handles = [Line2D([], [], color=c, lw=2, label=labels[cb]) for c, cb in zip(SERIES, codebooks)]
    handles += [Line2D([], [], color=TEXT_2, marker='o', lw=2, label='baseline (una línea por T)'),
                Line2D([], [], color=TEXT_2, marker='D', lw=2, label='diffusion')]
    fig.suptitle('Calidad de generación a lo largo del entrenamiento', color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8, labelcolor=TEXT)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main() -> int:
    """Lee el benchmark desde configs/ y lo ejecuta."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/evaluacion/benchmark_generation_d.yaml'))
    parser.add_argument('--resume', action='store_true', help='Reutiliza generaciones ya escritas')
    parser.add_argument('--report-only', action='store_true', help='Regenera informes desde summary.json')
    args = parser.parse_args()
    settings = yaml.safe_load(relative_path(str(args.config)).read_text())
    if args.report_only:
        write_reports(relative_path(settings['output']), settings)
    else:
        run(settings, args.resume)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
