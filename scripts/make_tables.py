"""Write the result tables of the paper as LaTeX from results/results.json and results/cost.json.

    python scripts/make_tables.py --out tables
"""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from cxrbench.models import MODELS, TYPES
from cxrbench.score import TASKS

RESULTS = Path(__file__).resolve().parent.parent / 'results'
AUROCS = list(TASKS)
ALL = AUROCS + ['ptx498']
HEAD = {'rsna': 'RSNA opacity', 'nih_pneumothorax': 'NIH PTX', 'nih_airspace': 'NIH airspace',
        'kermany': 'Kermany pneumonia', 'ptx498': 'PTX-498'}
PROMPTS = {'short': 'Short', 'long': 'Long', 'short_no_system': 'Short, no system instruction'}
UNREADABLE = 'unreadable'                       # below 90% coverage
DAGGER = '$^{\\dagger}$'                         # below 95% coverage
FONT = ['\\footnotesize', '\\setlength{\\tabcolsep}{3pt}']


def label(model):
    return MODELS[model].name + ('$^{\\ast}$' if MODELS[model].overlap else '')


def signed(x):
    return f'{x:+.3f}'.replace('-', '$-$')


def entry(variant, model, prompt, task):
    scores = variant['scores'][model]
    return scores.get('classifier' if prompt == 'short' and 'classifier' in scores else prompt, {}).get(task)


def lowest_coverage(e):
    return min(e['coverage'], e.get('coverage_negatives', 1))


def cell(e, task, ci):
    if not e['evaluable']:
        return UNREADABLE
    field, digits = ('sensitivity', 2) if task == 'ptx498' else ('auroc', 3)
    text = f'{e[field]:.{digits}f}'
    if ci:
        text += f"\\ci{{{e['lo']:.{digits}f}}}{{{e['hi']:.{digits}f}}}"
    return text + (DAGGER if lowest_coverage(e) < 0.95 else '')


def grouped(models, columns, row, titles=TYPES):
    """Rows of the given models with a heading before each model type."""
    lines, shown = [], None
    for k in models:
        if MODELS[k].type != shown:
            shown = MODELS[k].type
            lines.append(f'\\multicolumn{{{columns}}}{{l}}{{\\emph{{{titles[shown]}}}}} \\\\')
        lines.append('\\quad ' + ' & '.join(row(k)) + ' \\\\')
    return lines


def header(tasks, params=False):
    n, first = sum(t != 'ptx498' for t in tasks), 3 if params else 2
    return [' &' * params + f' & \\multicolumn{{{n}}}{{c}}{{AUROC}} & Sensitivity \\\\',
            f'\\cmidrule(lr){{{first}-{first + n - 1}}}\\cmidrule(lr){{{first + n}-{first + n}}}',
            'Model & ' + 'Params (B) & ' * params + ' & '.join(HEAD[t] for t in tasks) + ' \\\\']


def table(columns, head, body, font=FONT):
    return '\n'.join(font + [f'\\begin{{tabular}}{{@{{}}{columns}@{{}}}}', '\\toprule'] + head + ['\\midrule'] + body
                     + ['\\bottomrule', '\\end{tabular}']) + '\n'


def score_table(variant, prompt, tasks=ALL, open_only=False):
    """Scores with 95% confidence intervals."""
    models = [k for k in MODELS if entry(variant, k, prompt, 'rsna')
              and not (open_only and MODELS[k].type not in ('medical', 'general'))]
    row = lambda k: [label(k)] + [cell(entry(variant, k, prompt, t), t, True) for t in tasks]
    return table('l' + 'c' * len(tasks), header(tasks), grouped(models, 1 + len(tasks), row))


def with_auroc(main):
    """Models with an AUROC on all four tasks under the short prompt, and their mean AUROC."""
    out = {}
    for k in main['scores']:
        entries = [entry(main, k, 'short', t) for t in AUROCS]
        if all(e and e['evaluable'] for e in entries):
            out[k] = sum(e['auroc'] for e in entries) / len(entries)
    return {k: out[k] for k in MODELS if k in out}


def best_of_families(main):
    """The best model of each family by mean AUROC, and the open VLM with the highest AUROC on RSNA."""
    means = {k: v for k, v in with_auroc(main).items() if k != 'astra63'}
    best = {}
    for k in means:
        family = MODELS[k].family
        if family not in best or means[k] > means[best[family]]:
            best[family] = k
    rsna = {k: entry(main, k, 'short', 'rsna')['auroc'] for k in means if MODELS[k].type in ('medical', 'general')}
    keep = set(best.values()) | {max(rsna, key=rsna.get)}
    return [k for k in MODELS if k in keep]


def main_table(main, models, short):
    """Scores without intervals. Bold marks the highest and underlining the lowest printed value of a column."""
    printed = {t: {k: cell(entry(main, k, 'short', t), t, False) for k in models} for t in ALL}

    def row(k):
        name = label(k)
        if short:
            m = MODELS[k]
            name = f'{name[:-1]}, {m.year})' if name.endswith(')') else f'{name} ({m.year})'
            size = '--' if m.params is None else f'{m.params:,}'.replace(',', '{,}')
            name += ' & ' + size + (DAGGER if k == 'qwen4_35b' else '')      # 20.5 billion are in lookup tables
        cells = []
        for t in ALL:
            text, values = printed[t][k], [float(v.replace(DAGGER, '')) for v in printed[t].values() if v != UNREADABLE]
            if text != UNREADABLE:
                value = float(text.replace(DAGGER, ''))
                text = f'\\textbf{{{text}}}' if value == max(values) else text
                text = f'\\underline{{{text}}}' if value == min(values) else text
            cells.append(text)
        return [name] + cells

    titles = {**TYPES, 'classifier': 'Trained classifier'} if short else TYPES
    return table('l' + 'r' * short + 'c' * 5, header(ALL, short), grouped(models, 6 + short, row, titles))


def coverage_table(main):
    """Every model and prompt with coverage below 0.995 in at least one group of images."""
    body = []
    for k in MODELS:
        for prompt, name in PROMPTS.items():
            if MODELS[k].type == 'classifier' or not entry(main, k, prompt, 'rsna'):
                continue
            entries = [entry(main, k, prompt, t) for t in ALL]
            values = [e['coverage'] for e in entries] + [entries[-1]['coverage_negatives']]
            if min(values) < 0.995:
                cells = [f'{v:.3f}' + (DAGGER if v < 0.95 else '') for v in values]
                body.append(' & '.join([label(k), name] + cells) + ' \\\\')
    head = [' & & RSNA & \\multicolumn{2}{c}{NIH} & Kermany & \\multicolumn{2}{c}{PTX-498 sens.} \\\\',
            '\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}',
            'Model & Prompt & opacity & PTX & airspace & pneumonia & positives & NIH negatives \\\\']
    return table('llcccccc', head, body)


def box_rows(main, columns, cells):
    """Rows of all models with long-prompt boxes, then MAIRA-2."""
    boxes = main['localisation']
    models = [k for k in MODELS if k in boxes and k != 'maira2']
    rows = grouped(models, columns, lambda k: [label(k)] + [c for s in ('rsna', 'ptx498') for c in cells(boxes[k][s])])
    last = [label('maira2') + ' (own reports)'] + [c for s in ('rsna', 'ptx498') for c in cells(boxes['maira2'][s])]
    return rows + [f'\\multicolumn{{{columns}}}{{l}}{{\\emph{{Grounded-report model}}}} \\\\',
                   '\\quad ' + ' & '.join(last) + ' \\\\']


def localisation_table(main):
    def cells(e):
        if not e['evaluable']:
            return [UNREADABLE, '', '']
        return [f"{e['iou']:.3f}", f"{signed(e['gain'])}\\ci{{{signed(e['gain_lo'])}}}{{{signed(e['gain_hi'])}}}",
                f"{e['box_rate']:.2f}"]

    blind = main['localisation']['image_blind_box']
    first = 'Image-blind box & ' + ' & '.join(f"{blind[s]['iou']:.3f} & -- & 1.00" for s in ('rsna', 'ptx498')) + ' \\\\'
    head = [' & \\multicolumn{3}{c}{RSNA opacity boxes (200)} & \\multicolumn{3}{c}{PTX-498 masks (160)} \\\\',
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}', 'Model & IoU & Gain & Box rate & IoU & Gain & Box rate \\\\']
    return table('lcccccc', head, [first] + box_rows(main, 7, cells))


def shuffled_table(main):
    def cells(e):
        return [signed(e['shuffled']['diff']), f"{e['shuffled']['p']:.3f}"] if e['evaluable'] else [UNREADABLE, '']

    head = [' & \\multicolumn{2}{c}{RSNA} & \\multicolumn{2}{c}{PTX-498} \\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}',
            'Model & Observed $-$ shuffled & $p$ & Observed $-$ shuffled & $p$ \\\\']
    return table('lcccc', head, box_rows(main, 5, cells), FONT[:1])


def cost_table(cost):
    def number(x, digits):
        if x is None:
            return '--'
        x = Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
        return f'{x:,}'.replace(',', '{,}')

    body = [f"{MODELS[k].name} & {PROMPTS[p]} & {number(e['output_tokens_median'], 0)} & {number(e['usd_median'], 3)}"
            f" & {number(e['usd_total'], 0)} \\\\" for k in MODELS if k in cost for p, e in cost[k].items()]
    head = [' & & Output & \\multicolumn{2}{c}{USD} \\\\', '\\cmidrule(lr){4-5}',
            'Model & Prompt & tokens & per image & total \\\\']
    return table('llrrr', head, body, FONT[:1])


def tables():
    results = json.loads((RESULTS / 'results.json').read_text())
    main = results['main']
    return {'main_auroc': main_table(main, best_of_families(main), True),
            'app_main_full': main_table(main, list(with_auroc(main)), False),
            'app_main_ci': score_table(main, 'short'),
            'app_long': score_table(main, 'long'),
            'app_snosys': score_table(main, 'short_no_system', open_only=True),
            'app_adult': score_table(results['adult'], 'short', ['nih_pneumothorax', 'nih_airspace', 'ptx498']),
            'app_coverage': coverage_table(main),
            'app_localization': localisation_table(main),
            'app_shuffled': shuffled_table(main),
            'cost': cost_table(json.loads((RESULTS / 'cost.json').read_text()))}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='tables')
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in tables().items():
        (out / f'{name}.tex').write_text(text)
