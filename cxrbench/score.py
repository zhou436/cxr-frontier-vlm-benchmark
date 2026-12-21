"""Score all model answers.

    python -m cxrbench.score --data examples --out scored

The data folder holds images.json, answers.jsonl, masks.npz, and optionally classifiers.csv (see README.md).
The output folder receives results.json and roc_points.json, which hold no image names and no answers.
"""
import argparse
import csv
import json
import math
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from . import maira2, metrics
from .models import FRONTIER, HOSTED, MODELS, PROMPTED, of_type
from .parse import CUT_OFF, parse_answer

# task: image source, label field, score of the answer, strata of the bootstrap
TASKS = {'rsna': ('rsna', 'opacity', 'opacity', 'rsna_class'),
         'nih_pneumothorax': ('nih', 'pneumothorax', 'pneumothorax', 'pneumothorax'),
         'nih_airspace': ('nih', 'airspace_opacity', 'opacity', 'airspace_opacity'),
         'kermany': ('kermany', 'pneumonia', 'opacity', 'pneumonia')}
# image set: score, field with the groups of the shuffled-box control, image-blind box (chosen on other images)
BOX_SETS = {'rsna': ('opacity', 'view', [192, 384, 864, 736]),
            'ptx498': ('pneumothorax', 'site', [256, 128, 832, 288])}
SIZES = {'small': (0, 10_000), 'medium': (10_000, 35_001), 'large': (35_001, 1024 ** 2 + 1)}   # mask area in pixels
COMPARATORS = {'chexpert_densenet': ['densenet_chexpert'], 'mimic_densenet': ['densenet_mimic'],
               'medgemma': ['medgemma15_4b', 'medgemma_27b']}
BASE = {'medgemma1_4b': 'gemma3_4b', 'medgemma15_4b': 'gemma3_4b', 'medgemma_27b': 'gemma3_27b',
        'medgemma2_e4b': 'gemma4_e4b', 'medgemma2_26b': 'gemma4_26b', 'lingshu_7b': 'qwen25vl_7b',
        'lingshu_32b': 'qwen25vl_32b', 'huatuo2_8b': 'qwen3vl_8b'}          # medical model: its general base model


def read_answer(line):
    a = json.loads(line)
    cut_off = a.get('finish_reason') in CUT_OFF
    if a['prompt'] == 'own_report':
        parsed = maira2.parse_report(None if cut_off else a.get('findings'))
    else:
        parsed = parse_answer(a['text'], a['prompt'], a.get('finish_reason'))
    parsed.update(cut_off=cut_off, output_tokens=a.get('output_tokens'))
    return (a.get('run', 'main'), a['model'], a['prompt']), str(a['id']), parsed


def classifier_score(text):
    """Number in a cell of classifiers.csv, None if the cell is empty."""
    v = float(text or 'nan')
    return v if math.isfinite(v) else None


def add(answers, name, value):
    if name in answers:
        raise ValueError('answers.jsonl and classifiers.csv may hold one line per image, model, prompt, and run')
    answers[name] = value


def load(folder, pool):
    """Images in file order, and per (run, model, prompt) the parsed answer of each image."""
    folder = Path(folder)
    images = json.loads((folder / 'images.json').read_text())
    masks = np.load(folder / 'masks.npz') if (folder / 'masks.npz').exists() else {}
    for m in images:
        m['id'] = str(m['id'])
        if m['source'] == 'ptx498':
            m['reference'] = masks[m['id']]
        elif m['source'] == 'rsna' and m['opacity']:
            m['reference'] = metrics.box_mask(m.get('boxes') or [])
        if 'reference' in m and not m['reference'].any():
            raise ValueError('every positive RSNA image needs boxes and every PTX-498 image a mask that is not empty')
    if len({m['id'] for m in images}) < len(images):
        raise ValueError('image ids must be unique, and 1 and "1" count as the same id')
    runs = {}
    with open(folder / 'answers.jsonl', encoding='utf-8') as f:
        for run, name, parsed in pool.imap(read_answer, f, chunksize=200):
            add(runs.setdefault(run, {}), name, parsed)
    if (folder / 'classifiers.csv').exists():
        with open(folder / 'classifiers.csv', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                scores = {k: classifier_score(row[k]) for k in ('opacity', 'pneumonia', 'pneumothorax')}
                add(runs.setdefault(('main', row['model'], 'classifier'), {}), row['id'], scores)
    return images, runs


def middle(values):
    """Median of the values that are not None."""
    values = [v for v in values if v is not None]
    return median(values) if values else None


def column(answers, images, field):
    """One score per image, None if the answer is missing or unreadable."""
    return [answers.get(m['id'], {}).get(field) for m in images]


def task_data(images, answers, task, prompt):
    source, label, field, stratum = TASKS[task]
    if prompt == 'classifier' and task == 'kermany':
        field = 'pneumonia'                     # the classifiers have an output for pneumonia
    chosen = [m for m in images if m['source'] == source]
    return chosen, [m[label] for m in chosen], column(answers, chosen, field), [m[stratum] for m in chosen]


def pneumothorax_sets(images, answers):
    """Scores of the PTX-498 images and of the NIH images without pneumothorax, which set the threshold."""
    positives = [m for m in images if m['source'] == 'ptx498']
    negatives = [m for m in images if m['source'] == 'nih' and not m['pneumothorax']]
    return positives, column(answers, positives, 'pneumothorax'), column(answers, negatives, 'pneumothorax')


def score_prompt(images, answers, prompt):
    """AUROC per task and PTX-498 sensitivity of one model under one prompt."""
    out = {}
    for task in TASKS:
        chosen, y, s, strata = task_data(images, answers, task, prompt)
        if not chosen:
            continue
        out[task] = metrics.auroc_ci(y, s, strata)
        out[task]['distinct_scores'] = len({v for v in s if v is not None})
        if task == 'rsna':
            for name, other in (('rsna_vs_normal', 'Normal'), ('rsna_vs_other_abnormal', 'No Lung Opacity / Not Normal')):
                keep = [i for i, c in enumerate(strata) if c in ('Lung Opacity', other)]
                out[name] = metrics.auroc_ci([y[i] for i in keep], [s[i] for i in keep], [strata[i] for i in keep])
    chosen, positives, negatives = pneumothorax_sets(images, answers)
    if chosen and negatives:
        e = out['ptx498'] = metrics.sensitivity_ci(positives, negatives)
        if e['evaluable']:
            nih = column(answers, [m for m in images if m['source'] == 'nih' and m['pneumothorax']], 'pneumothorax')
            if metrics.coverage(nih) >= metrics.MIN_COVERAGE:
                e['nih_sensitivity'] = metrics.sensitivity_above(nih, e['threshold'])
            e['by_size'] = {}
            for size, (lo, hi) in SIZES.items():
                group = [s for m, s in zip(chosen, positives) if lo <= m['reference'].sum() < hi]
                if group:
                    e['by_size'][size] = {'n': len(group), 'evaluable': metrics.coverage(group) >= metrics.MIN_COVERAGE}
                    if e['by_size'][size]['evaluable']:
                        e['by_size'][size]['sensitivity'] = metrics.sensitivity_above(group, e['threshold'])
    return out


def score_report(images, answers):
    """Sensitivity and specificity of the yes or no decisions of MAIRA-2."""
    out = {}
    for task in TASKS:
        chosen, y, s, _ = task_data(images, answers, task, 'own_report')
        if not chosen:
            continue
        positives, negatives = [v for v, t in zip(s, y) if t], [v for v, t in zip(s, y) if not t]
        e = out[task] = {'n': len(y), 'coverage': metrics.coverage(s)}
        e['evaluable'] = min(metrics.coverage(positives), metrics.coverage(negatives)) >= metrics.MIN_COVERAGE
        if e['evaluable']:
            e['sensitivity'] = metrics.sensitivity_above(positives, 0.5)
            e['specificity'] = float(np.mean([v is not None and v < 0.5 for v in negatives]))
    return out


def score_boxes(images, answers):
    """Box overlap on the positive images, its gain over the image-blind box, and the shuffled-box control."""
    out = {}
    for name, (finding, group, blind) in BOX_SETS.items():
        chosen = [m for m in images if m['source'] == name and 'reference' in m]
        if not chosen:
            continue
        references = [m['reference'] for m in chosen]
        fixed = np.array([metrics.iou([blind], r) for r in references])
        if answers is None:                     # the image-blind box itself
            mean, lo, hi = metrics.mean_ci(fixed)
            out[name] = {'n': len(chosen), 'iou': mean, 'lo': lo, 'hi': hi}
            continue
        e = out[name] = {'n': len(chosen), 'coverage': metrics.coverage(column(answers, chosen, finding))}
        e['evaluable'] = e['coverage'] >= metrics.MIN_COVERAGE
        if e['evaluable']:
            boxes = [answers.get(m['id'], {}).get(f'{finding}_boxes') or [] for m in chosen]
            ious = np.array([metrics.iou(b, r) for b, r in zip(boxes, references)])
            e['iou'], e['lo'], e['hi'] = metrics.mean_ci(ious)
            e['gain'], e['gain_lo'], e['gain_hi'] = metrics.mean_ci(ious - fixed)
            e['box_rate'] = float(np.mean([bool(b) for b in boxes]))
            e['shuffled'] = metrics.shuffled_boxes(boxes, references, [m[group] for m in chosen])
    return out


IMAGES = []


def set_images(images):
    IMAGES[:] = images


def score_model(job):
    variant, answers, prompt = job
    images = [m for m in IMAGES if m[variant]]
    if prompt == 'own_report':
        scores = score_report(images, answers)
    else:
        scores = score_prompt(images, answers, prompt)
    boxes = score_boxes(images, answers) if variant == 'main' and prompt in ('long', 'own_report') else None
    given = [answers[m['id']] for m in images if m['id'] in answers]
    return scores, boxes, {'n': len(given), 'cut_off': sum(a.get('cut_off', False) for a in given),
                           'median_output_tokens': middle(a.get('output_tokens') for a in given)}


def rsna_tests(images, runs, frontier):
    """Paired tests of the frontier VLMs on RSNA, short prompt, Holm-adjusted within each group of comparators."""
    def scores(model):
        prompt = 'classifier' if MODELS[model].type == 'classifier' else 'short'
        return task_data(images, runs['main', model, prompt], 'rsna', prompt)

    out = {}
    for name, others in COMPARATORS.items():
        pairs = {}
        for a in frontier:
            for b in others:
                _, y, s, strata = scores(a)
                pairs[f'{a} - {b}'] = metrics.auroc_difference(y, s, scores(b)[2], strata)
        for e, p in zip(pairs.values(), metrics.holm([1.0 if e.get('p') is None else e['p'] for e in pairs.values()])):
            if e.get('p') is not None:
                e['p_holm'] = float(p)
        out[name] = pairs
    return out


def compare_repeat(images, first, second):
    """Opacity scores of two runs on the RSNA images of the second run. Unreadable answers get the worst rank in the
    AUROC and are left out of the other measures."""
    chosen = [m for m in images if m['source'] == 'rsna' and m['id'] in second]
    a, b = column(first, chosen, 'opacity'), column(second, chosen, 'opacity')
    keep = [i for i in range(len(chosen)) if a[i] is not None and b[i] is not None]
    if len(keep) < max(4, metrics.MIN_COVERAGE * len(chosen)):
        return {'n': len(chosen), 'n_readable': len(keep), 'evaluable': False}
    y = np.array([m['opacity'] for m in chosen])
    p, q = np.array([a[i] for i in keep]), np.array([b[i] for i in keep])
    varied = len(set(p)) > 1 and len(set(q)) > 1
    out = {'n': len(chosen), 'n_readable': len(keep), 'evaluable': True,
           'spearman': float(spearmanr(p, q).statistic) if varied else None,
           'median_abs_change': float(np.median(np.abs(p - q))),
           'share_crossing_0.5': float(np.mean((p >= 0.5) != (q >= 0.5)))}
    if len(set(y)) < 2:
        return out
    a, b = metrics.worst_rank(y, a), metrics.worst_rank(y, b)
    classes = [m['rsna_class'] for m in chosen]
    order = list(dict.fromkeys(classes))        # strata in order of appearance
    strata = [order.index(c) for c in classes]
    lo, hi = metrics.interval(metrics.bootstrap_auroc(y, a, strata) - metrics.bootstrap_auroc(y, b, strata))
    first, second = metrics.auroc(y, a), metrics.auroc(y, b)
    return {**out, 'auroc_first': first, 'auroc_second': second, 'diff': first - second, 'lo': lo, 'hi': hi}


def compare_route(images, first, second, prompt):
    """The same prompt sent through the other access route. Differences are other route minus main run."""
    chosen = [m for m in images if m['id'] in second]
    out = {'n': len(chosen)}
    for name, answers in (('main', first), ('other', second)):
        tokens = [answers[m['id']].get('output_tokens') for m in chosen if m['id'] in answers]
        out[f'median_output_tokens_{name}'] = middle(tokens)
    for task in TASKS:
        some, y, s, strata = task_data(chosen, second, task, prompt)
        if some:
            out[task] = metrics.auroc_difference(y, s, task_data(chosen, first, task, prompt)[2], strata)
            out[task]['n'] = len(some)
    pair = [pneumothorax_sets(chosen, answers)[1:] for answers in (second, first)]
    if all(pair[0]):
        other, main = (metrics.sensitivity_ci(*p) for p in pair)
        out['ptx498'] = {'n': other['n'], 'evaluable': other['evaluable'] and main['evaluable']}
        if out['ptx498']['evaluable']:
            out['ptx498']['diff'] = other['sensitivity'] - main['sensitivity']
    return out


def mean_coverage(tasks):
    """Exact mean of the coverage over the tasks with images."""
    shares = [Fraction(round(tasks[t]['coverage'] * tasks[t]['n']), tasks[t]['n']) for t in TASKS if t in tasks]
    return sum(shares) / len(shares)


def compare_prompts(scores, answers):
    """Change in AUROC from the short to the long prompt, and to the short prompt without system instruction."""
    def aurocs(model, prompt):
        runs = scores.get(model, {}).get(prompt, {})
        return {t: runs[t]['auroc'] for t in TASKS if t in runs and runs[t]['evaluable']}

    def changes(model, prompt):
        short, other = aurocs(model, 'short'), aurocs(model, prompt)
        return {t: other[t] - short[t] for t in TASKS if t in short and t in other}

    out = {'by_type': {}, 'by_model': {}, 'medical_and_base': {}}
    for kind in PROMPTED:
        long = {k: changes(k, 'long') for k in of_type(kind)}
        medians = {k: median(c.values()) for k, c in long.items() if c}
        if not medians:
            continue
        every = [v for c in long.values() for v in c.values()]
        ran = [k for k in long if 'long' in scores.get(k, {}) and aurocs(k, 'short')]
        readable = [k for k in medians if mean_coverage(scores[k]['long']) >= Fraction(99, 100)]
        out['by_model'].update({k: {'median': medians[k], 'largest': max(long[k].values(), key=abs)} for k in medians})
        out['by_type'][kind] = {
            'aurocs': len(every), 'median': median(every), 'smallest': min(every), 'largest': max(every),
            'drops_over_0.05': sum(v < -0.05 for v in every),
            'models': len(medians), 'models_with_negative_median': sum(v < 0 for v in medians.values()),
            'wilcoxon_p': (float(wilcoxon(list(medians.values())).pvalue)
                           if len(medians) > 1 and any(medians.values()) else None),
            'models_99_percent_readable': len(readable),
            'median_99_percent_readable': median([v for k in readable for v in long[k].values()]) if readable else None,
            'answers': sum(answers[k]['long']['n'] for k in ran),
            'answers_cut_off': sum(answers[k]['long']['cut_off'] for k in ran),
            'median_output_tokens': middle(answers[k]['long']['median_output_tokens'] for k in ran)}
    medians = {k: e['median'] for k, e in out['by_model'].items()}
    out['medical_and_base'] = {k: {'base': b, 'medical_median': medians[k], 'base_median': medians[b]}
                               for k, b in BASE.items() if k in medians and b in medians}
    hosted = [medians[k] for k in HOSTED if k in medians]
    out['median_of_medians_hosted'] = median(hosted) if hosted else None
    bare = []
    for k in of_type('medical') + of_type('general'):
        a, b = changes(k, 'long'), changes(k, 'short_no_system')
        bare += [(k, t, v, a.get(t)) for t, v in b.items()]
    if bare:
        shared = [(v, w) for _, _, v, w in bare if w is not None]
        k, t, v, _ = max(bare, key=lambda x: abs(x[2]))
        out['system_instruction'] = {
            'aurocs': len(bare), 'largest': {'model': k, 'task': t, 'change': v}, 'aurocs_all_three_prompts': len(shared),
            'over_0.04_without_instruction': sum(abs(v) > 0.04 for v, _ in shared),
            'over_0.04_long_prompt': sum(abs(w) > 0.04 for _, w in shared)}
    return out


def score_images(images, runs, variant, pool):
    images = [m for m in images if m[variant]]
    keys = [(m, p) for run, m, p in runs if run == 'main']
    scored = pool.map(score_model, [(variant, runs['main', m, p], p) for m, p in keys], chunksize=1)
    out = {'n_images': len(images), 'scores': {}, 'answers': {}, 'localisation': {}}
    if variant == 'main':                       # the other set differs in NIH images only, which have no boxes
        out['localisation']['image_blind_box'] = score_boxes(images, None)
    for (model, prompt), (scores, boxes, answers) in zip(keys, scored):
        out['scores'].setdefault(model, {})[prompt] = scores
        if boxes:
            out['localisation'][model] = boxes
        if prompt != 'classifier':
            out['answers'].setdefault(model, {})[prompt] = answers
    return out


def roc_points(images, runs, scores):
    out = {}
    for (run, model, prompt), answers in runs.items():
        if run != 'main' or prompt not in ('short', 'classifier'):
            continue
        for task in TASKS:
            if scores[model][prompt].get(task, {}).get('evaluable'):
                _, y, s, _ = task_data(images, answers, task, prompt)
                fpr, tpr = metrics.roc_curve(y, metrics.worst_rank(y, s))
                out.setdefault(task, {})[model] = {'fpr': [round(float(v), 5) for v in fpr],
                                                   'tpr': [round(float(v), 5) for v in tpr]}
    return out


def main(args=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True, help='folder with images.json, answers.jsonl, masks.npz, classifiers.csv')
    ap.add_argument('--out', required=True, help='folder for results.json and roc_points.json')
    ap.add_argument('--workers', type=int, default=None)
    a = ap.parse_args(args)
    with Pool(a.workers) as pool:
        images, runs = load(a.data, pool)
    results = {}
    with Pool(a.workers, set_images, (images,)) as pool:
        for variant in ('main', 'adult'):
            results[variant] = score_images(images, runs, variant, pool)
    main_images = [m for m in images if m['main']]
    r = results['main']
    r['prompt_change'] = compare_prompts(r['scores'], r['answers'])
    needed = {m for others in COMPARATORS.values() for m in others}
    ready = {m for run, m, p in runs if run == 'main' and p in ('short', 'classifier')}
    r['rsna_tests'] = {}
    for name, frontier in (('main', FRONTIER), ('with_astra63', ['fable', 'astra63', 'gemini'])):
        if needed | set(frontier) <= ready and any(m['source'] == 'rsna' for m in main_images):
            r['rsna_tests'][name] = rsna_tests(main_images, runs, frontier)
    r['repeat'], r['access_route'] = {}, {}
    for (run, model, prompt), answers in runs.items():
        first = runs.get(('main', model, prompt), {})
        if run == 'repeat':
            r['repeat'].setdefault(model, {})[prompt] = compare_repeat(main_images, first, answers)
        elif run != 'main':                     # the name of the other access route
            r['access_route'].setdefault(run, {}).setdefault(model, {})[prompt] = compare_route(
                main_images, first, answers, prompt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(results, indent=1, allow_nan=False) + '\n')
    (out / 'roc_points.json').write_text(json.dumps(roc_points(main_images, runs, r['scores'])) + '\n')
    print(f'{len(images)} images, {len(r["scores"])} models, results in {out}')


if __name__ == '__main__':
    main()
