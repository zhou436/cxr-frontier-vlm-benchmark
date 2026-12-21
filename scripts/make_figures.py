"""Draw the result figures of the paper from results/results.json and results/roc_points.json.

    python scripts/make_figures.py --out figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from cxrbench.models import FRONTIER, MODELS, PROMPTED, TYPES, of_type
from cxrbench.score import TASKS

RESULTS = Path(__file__).resolve().parent.parent / 'results'
MAIN = json.loads((RESULTS / 'results.json').read_text())['main']
ROC = json.loads((RESULTS / 'roc_points.json').read_text())
SHORT_NAME = {'fable': 'Fable', 'astra': 'Astra', 'gemini': 'Gemini', 'densenet_chexpert': 'CheXpert DenseNet'}
TOP = 4                                         # models per type drawn in their own shade

# one hue per model type, dark to light for the strongest models, and a pale tint for all others
FRONTIER_COLOUR = {'astra': '#E64B35', 'fable': '#F39B7F', 'gemini': '#7E1A12'}
SHADES = {'frontier': ['#7E1A12', '#E64B35', '#F39B7F'], 'medical': ['#00715F', '#00A087', '#4FC1A9', '#91D1C2'],
          'general': ['#3C5488', '#6177A8', '#8491B4', '#4D6FA0'], 'classifier': ['#4D4D4D', '#999999']}
PALE = {'medical': '#00A08766', 'general': '#3C548866', 'classifier': '#4D4D4D66'}
LINE = {'frontier': '-', 'medical': '-', 'general': (0, (4, 1.5)), 'classifier': (0, (1, 1.2))}
WIDTH = {'frontier': 1.8, 'medical': 1.1, 'general': 1.1, 'classifier': 1.3}
INK, GRID, GREY = '#333333', '#d9d9d9', '#8a8a8a'

plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 7.5, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'pdf.fonttype': 42,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})


def auroc(model, prompt, task):
    """AUROC, or None if the model did not run or gave too few readable answers."""
    scores = MAIN['scores'][model]
    e = scores.get('classifier' if 'classifier' in scores else prompt, {}).get(task)
    return e['auroc'] if e and e['evaluable'] else None


def mean_auroc(model):
    values = [auroc(model, 'short', t) for t in TASKS]
    return None if None in values else sum(values) / len(values)


# models of each type with an AUROC on every task, best mean AUROC first
RANKED = {t: sorted([k for k in of_type(t) if mean_auroc(k) is not None], key=mean_auroc, reverse=True) for t in TYPES}


def colour(model):
    kind = MODELS[model].type
    if kind == 'frontier':
        return FRONTIER_COLOUR[model]
    top = RANKED[kind][:TOP]
    return SHADES[kind][top.index(model)] if model in top else PALE[kind]


def is_pale(model):
    return colour(model) == PALE.get(MODELS[model].type)


def save(fig, out, name):
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def hide_spines(ax, sides):
    for side in sides:
        ax.spines[side].set_visible(False)


def roc_figure(out):
    """ROC curves under the short prompt. Highlighted: the frontier VLMs and the best model of every other type."""
    panels = {'rsna': '(a) RSNA lung opacity', 'nih_pneumothorax': '(b) NIH pneumothorax',
              'nih_airspace': '(c) NIH airspace opacity', 'kermany': '(d) Kermany pneumonia'}
    best = FRONTIER + [RANKED[t][0] for t in ('medical', 'general', 'classifier')]
    w, h, side, x0, y0, gap = 6.5, 2.88, 1.35, 0.36, 1.20, 0.20          # inches
    fig = plt.figure(figsize=(w, h))
    for n, (task, title) in enumerate(panels.items()):
        curves = ROC[task]
        ax = fig.add_axes([(x0 + n * (side + gap)) / w, y0 / h, side / w, side / h])
        ax.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.6, color='#9c9c9c', zorder=1)
        ax.text(0.74, 0.66, 'chance', rotation=45, rotation_mode='anchor', ha='center', va='top', fontsize=6.5,
                color='#7a7a7a', zorder=1)
        for kind in TYPES:
            for k in of_type(kind):
                if k in curves and k not in best:
                    ax.plot(curves[k]['fpr'], curves[k]['tpr'], color=PALE[kind], lw=0.5, ls=LINE[kind], zorder=2)
        for k in sorted(best, key=lambda k: -auroc(k, 'short', task)):
            kind = MODELS[k].type
            ax.plot(curves[k]['fpr'], curves[k]['tpr'], color=colour(k), alpha=0.92, ls=LINE[kind], zorder=3,
                    lw=1.8 if kind == 'frontier' else 1.0, solid_joinstyle='round',
                    label=f"{SHORT_NAME.get(k, MODELS[k].name)} {auroc(k, 'short', task):.3f}")
        if task == 'nih_pneumothorax':          # operating points at the threshold also used for PTX-498
            for k in FRONTIER:
                e = MAIN['scores'][k]['short']['ptx498']
                ax.plot(1 - e['specificity'], e['nih_sensitivity'], 'o', ms=3.2, mfc='white', mec=colour(k), mew=1.0,
                        zorder=5)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xticklabels=['0', '0.5', '1'],
               yticklabels=['0', '0.5', '1'] if n == 0 else [])
        ax.set_xlabel('False-positive rate', labelpad=1.5)
        if n == 0:
            ax.set_ylabel('True-positive rate', labelpad=1.5)
        hide_spines(ax, ('top', 'right'))
        ax.text(0, 1.04, title, transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5, color=INK)
        ax.legend(loc='upper left', bbox_to_anchor=(-0.08, -0.25), frameon=False, handlelength=0.9, handletextpad=0.3,
                  labelspacing=0.2, borderpad=0, borderaxespad=0, fontsize=7)
    save(fig, out, 'fig_roc')


RADAR_AXES = [('RSNA\nAUROC', 0.4, 1.0), ('NIH airspace\nAUROC', 0.4, 1.0), ('NIH PTX\nAUROC', 0.4, 1.0),
              ('PTX-498\nsensitivity', 0.0, 1.0), ('Kermany\nAUROC', 0.4, 1.0), ('RSNA\nIoU', 0.0, 0.5),
              ('PTX-498\nIoU', 0.0, 0.5)]


def radar_values(model):
    """The seven measures as a fraction of each axis, None where there is no value."""
    scores = MAIN['scores'][model]
    e = scores.get('classifier', scores.get('short'))['ptx498']
    boxes = MAIN['localisation'].get(model, {})
    values = [auroc(model, 'short', 'rsna'), auroc(model, 'short', 'nih_airspace'),
              auroc(model, 'short', 'nih_pneumothorax'), e.get('sensitivity'), auroc(model, 'short', 'kermany'),
              boxes.get('rsna', {}).get('iou'), boxes.get('ptx498', {}).get('iou')]
    return [None if v is None else float(np.clip((v - lo) / (hi - lo), 0, 1))
            for v, (_, lo, hi) in zip(values, RADAR_AXES)]


def radar_figure(out):
    n, radius = len(RADAR_AXES), 0.60
    angle = np.pi / 2 - 2 * np.pi * np.arange(n) / n                     # clockwise from the top
    pw, ph, legend = 3.25, 1.80, 0.68                                    # one panel and the legend, inches
    w, h = 2 * pw, 2 * ph + legend
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis('off')

    def outline(cx, cy, model, color, lw, ls, z, fill=False):
        points = [None if v is None else (cx + radius * v * np.cos(a), cy + radius * v * np.sin(a))
                  for v, a in zip(radar_values(model), angle)]
        for j in range(n):
            a, b = points[j], points[(j + 1) % n]
            if a and b:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='round',
                        dash_capstyle='butt')
            if a and not b and points[j - 1] is None:                    # a value without neighbours is a dot
                ax.plot(*a, 'o', ms=2.2, color=color, zorder=z)
        if fill and all(points):
            ax.fill(*zip(*points), color=color, alpha=0.10, lw=0, zorder=1)

    best = [k for t in TYPES for k in RANKED[t][:{'frontier': 3, 'classifier': 1}.get(t, 2)]]
    for p, kind in enumerate(PROMPTED + ['best']):
        ox, oy = (p % 2) * pw, legend + (1 - p // 2) * ph
        cx, cy = ox + 1.74, oy + 0.95
        ring = np.append(angle, angle[0])
        for r in (0.2, 0.4, 0.6, 0.8, 1.0):
            ax.plot(cx + radius * r * np.cos(ring), cy + radius * r * np.sin(ring), color=GRID, lw=0.5, zorder=0)
        for (name, _, _), a in zip(RADAR_AXES, angle):
            c, s = np.cos(a), np.sin(a)
            ax.plot([cx, cx + radius * c], [cy, cy + radius * s], color=GRID, lw=0.5, zorder=0)
            ax.text(cx + (radius + 0.05) * c, cy + (radius + 0.05) * s, name, fontsize=7, color=INK, linespacing=1.0,
                    ha='left' if c > 0.3 else 'right' if c < -0.3 else 'center',
                    va='bottom' if s > 0.9 else 'top' if s < -0.9 else 'center')
        title = 'Best of each type' if kind == 'best' else TYPES[kind]
        ax.text(ox + 0.06, oy + ph - 0.04, f'({"abcd"[p]}) {title}', ha='left', va='top', fontsize=8, fontweight='bold',
                color=INK)
        if kind == 'best':
            for i, k in reversed(list(enumerate(best))):
                outline(cx, cy, k, colour(k), WIDTH[MODELS[k].type], LINE[MODELS[k].type], 10 + len(best) - i)
            continue
        if kind != 'frontier':
            outline(cx, cy, 'astra', GREY, 0.8, '-', 4)
        for k in RANKED[kind][TOP:]:
            outline(cx, cy, k, PALE[kind], 0.6, LINE[kind], 2)
        for i, k in reversed(list(enumerate(RANKED[kind][:TOP]))):
            outline(cx, cy, k, colour(k), WIDTH[kind], LINE[kind], 10 + TOP - i, fill=i == 0)
    for kind, x in zip(TYPES, (0.06, 1.42, 3.20, 4.86)):
        shown = RANKED[kind][:1 if kind == 'classifier' else TOP]
        rows = [(colour(k), WIDTH[kind], LINE[kind], MODELS[k].name.replace('-121', '')) for k in shown]
        if kind == 'classifier':
            rows += [(GREY, 0.8, '-', 'Astra, repeated in (b) and (c)'),
                     (PALE['medical'], 0.6, '-', 'Other open medical VLMs'),
                     (PALE['general'], 0.6, LINE['general'], 'Other open general VLMs')]
        ax.text(x, legend - 0.04, 'Other lines' if kind == 'classifier' else TYPES[kind], ha='left', va='top',
                fontsize=7, fontweight='bold', color=INK)
        fig.legend([Line2D([], [], color=c, lw=lw, ls=ls) for c, lw, ls, _ in rows], [r[3] for r in rows],
                   loc='upper left', bbox_to_anchor=(x / w, (legend - 0.18) / h), frameon=False, handlelength=1.5,
                   handletextpad=0.35, labelspacing=0.25, borderpad=0, borderaxespad=0, fontsize=7)
    save(fig, out, 'fig_radar')


def box_gains():
    """Gain in IoU over the image-blind box with its interval, per image set and model."""
    return {(s, k): (e['gain'], e['gain_lo'], e['gain_hi']) for k, sets in MAIN['localisation'].items()
            if k not in ('image_blind_box', 'astra63') for s, e in sets.items() if e['evaluable']}


def box_figure(out, name, one_per_family):
    gains = box_gains()
    rows = []                                                            # (model type, model or None for a heading)
    for kind in PROMPTED:
        models = [k for k in of_type(kind) if ('rsna', k) in gains or ('ptx498', k) in gains]
        models.sort(key=lambda k: -gains.get(('rsna', k), (-9,))[0])
        if one_per_family:                                               # largest RSNA gain, else largest PTX-498 gain
            def rank(k):
                return ('rsna', k) in gains, gains.get(('rsna', k), (0,))[0], gains.get(('ptx498', k), (-9,))[0]
            family = {}
            for k in models:
                f = MODELS[k].family
                family[f] = k if f not in family or rank(k) > rank(family[f]) else family[f]
            models = [k for k in models if k in family.values()]
        rows += [(kind, None)] + [(kind, k) for k in models + ['maira2'] * (kind == 'medical')]
    row, w, top, bottom, left, gap = 0.118, 6.5, 0.34, 0.40, 1.62, 0.30  # inches
    height = row * len(rows)
    h, pw = top + bottom + height, (w - left - gap) / 2
    fig = plt.figure(figsize=(w, h))
    limits = {'rsna': [-0.24, 0.24], 'ptx498': [-0.14, 0.17]}
    for s, lim in limits.items():                                        # widen in steps of 0.02 to hold every interval
        lo, hi = min(g[1] for (t, _), g in gains.items() if t == s), max(g[2] for (t, _), g in gains.items() if t == s)
        if lo <= lim[0]:
            lim[0] = round(np.floor((lo - 0.01) / 0.02) * 0.02, 2)
        if hi >= lim[1]:
            lim[1] = round(np.ceil((hi + 0.01) / 0.02) * 0.02, 2)
    titles = {'rsna': '(a) RSNA opacity boxes, 200 images', 'ptx498': '(b) PTX-498 pneumothorax masks, 160 images'}
    for p, (s, title) in enumerate(titles.items()):
        ax = fig.add_axes([(left + p * (pw + gap)) / w, bottom / h, pw / w, height / h])
        ax.set(xlim=limits[s], ylim=(-0.6, len(rows) - 0.4), yticks=[])
        for i, (kind, k) in enumerate(rows):
            y = len(rows) - 1 - i
            if k is None:
                if i:
                    ax.axhline(y + 0.5, color=GRID, lw=0.5, zorder=0)
            elif (s, k) not in gains:
                ax.text(0.005, y, 'unreadable', ha='left', va='center', fontsize=6.5, color='#7a7a7a', zorder=4)
            elif k == 'maira2':
                g, lo, hi = gains[s, k]
                ax.errorbar(g, y, xerr=[[g - lo], [hi - g]], fmt='D', ms=3.2, mfc='white', mec=SHADES[kind][0], mew=0.9,
                            ecolor=INK, elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=4)
            else:
                g, lo, hi = gains[s, k]
                edge = colour(k) if kind == 'frontier' else SHADES[kind][0]
                ax.barh(y, g, height=0.72, color=colour(k), edgecolor=edge, linewidth=0.7, zorder=2)
                ax.plot([lo, hi], [y, y], color=INK, lw=0.6, zorder=3, solid_capstyle='butt')
                for x in (lo, hi):
                    ax.plot([x, x], [y - 0.18, y + 0.18], color=INK, lw=0.6, zorder=3)
            if p == 0:
                text = TYPES[kind] if k is None else 'MAIRA-2 (own reports)' if k == 'maira2' else MODELS[k].name
                ax.text(-0.02 - (left - (0.06 if k is None else 0.12)) / pw, y, text, transform=ax.get_yaxis_transform(),
                        ha='left', va='center', fontsize=7, fontweight='bold' if k is None else 'normal',
                        color=SHADES[kind][0] if k is None else INK)
        ax.axvline(0, color=INK, lw=0.8, zorder=3)
        ax.text(0, len(rows) - 0.4, '0 = image-blind box', ha='center', va='bottom', fontsize=7, color=INK)
        ax.xaxis.grid(True, color=GRID, lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        hide_spines(ax, ('top', 'right', 'left'))
        ax.set_xlabel('IoU gain over the image-blind box', labelpad=1.5)
        ax.text(0, 1 + 0.17 / height, title, transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5, color=INK)
    save(fig, out, name)


def spread(ys, gap, lo, hi):
    """Move label heights apart by at least gap within [lo, hi], keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    y = [ys[i] for i in order]
    for _ in range(200):
        moved = False
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < gap - 1e-9:
                d = (gap - (y[i] - y[i - 1])) / 2
                y[i - 1] -= d
                y[i] += d
                moved = True
        y = [min(max(v, lo + i * gap), hi - (len(y) - 1 - i) * gap) for i, v in enumerate(y)]
        if not moved:
            break
    return [y[order.index(i)] for i in range(len(ys))]


def prompt_figure(out):
    """One line per model from its short-prompt to its long-prompt AUROC."""
    panels = {'rsna': 'RSNA opacity', 'nih_pneumothorax': 'NIH pneumothorax', 'nih_airspace': 'NIH airspace opacity',
              'kermany': 'Kermany pneumonia'}
    models = [k for t in PROMPTED for k in of_type(t)
              if 'long' in MAIN['scores'][k] and any(auroc(k, 'short', task) is not None for task in TASKS)]
    models.sort(key=lambda k: (MODELS[k].type == 'frontier', not is_pale(k)))
    w, h, x0, y0, pw, ph, gap = 6.5, 2.35, 0.40, 0.30, 0.62, 1.78, 0.88  # inches
    low, floor = 0.40, 0.405                                             # axis start, height of the 'no score' marks
    fig = plt.figure(figsize=(w, h))
    for p, (task, title) in enumerate(panels.items()):
        ax = fig.add_axes([(x0 + p * (pw + gap)) / w, y0 / h, pw / w, ph / h])
        ax.set(xlim=(-0.12, 1.0), ylim=(low - 0.015, 1.0))
        for x in (0, 1):
            ax.axvline(x, color=GRID, lw=0.6, zorder=0)
        pairs = {k: (auroc(k, 'short', task), auroc(k, 'long', task)) for k in models}
        lost = [k for k in models if pairs[k][0] is not None and pairs[k][1] is None]
        for k in models:
            a, b = pairs[k]
            kind = MODELS[k].type
            frontier, dark = kind == 'frontier', SHADES[kind][1] if is_pale(k) else colour(k)
            z, size = 6 if frontier else 2 if is_pale(k) else 3, 2.6 if frontier else 1.6
            if a is None:
                continue
            if b is None:
                x = 1 + 0.035 * (lost.index(k) - (len(lost) - 1) / 2)
                ax.plot(x, floor, marker='x', ms=3.2, mew=0.9, color=dark, zorder=7, clip_on=False)
                ax.plot(0, a, 'o', ms=size, color=colour(k), zorder=z, mew=0)
                ax.plot([0, x], [a, floor], color=dark, lw=0.6, ls=(0, (1.5, 1.5)), zorder=z)
            else:
                ax.plot([0, 1], [a, b], color=colour(k), lw=1.5 if frontier else 0.7, ls=LINE[kind], zorder=z,
                        solid_capstyle='round', marker='o', ms=size, mew=0)
        both = [k for k in models if None not in pairs[k] and MODELS[k].type != 'frontier']
        in_order = sorted(both, key=lambda k: (PROMPTED.index(MODELS[k].type), list(MODELS).index(k)))
        named = FRONTIER + sorted(in_order, key=lambda k: pairs[k][1] - pairs[k][0])[:3]
        for k, y in zip(named, spread([pairs[k][1] for k in named], 0.043, low + 0.03, 0.995)):
            c = colour(k) if k in FRONTIER else SHADES[MODELS[k].type][0]
            ax.plot([1.02, 1.07], [pairs[k][1], y], color=c, lw=0.4, clip_on=False)
            ax.text(1.09, y, SHORT_NAME.get(k, MODELS[k].name), ha='left', va='center', fontsize=7, color=c, clip_on=False)
        if lost:
            ax.text(1.14, floor, f'{len(lost)} models', ha='left', va='center', fontsize=7, color=INK, clip_on=False)
        ax.set_xticks([0, 1], ['short', 'long'])
        ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        ax.set_yticks(ticks, [f'{t:g}' for t in ticks] if p == 0 else [''] * len(ticks))
        ax.tick_params(axis='both', length=0, pad=2)
        if p == 0:
            ax.set_ylabel('AUROC', labelpad=1.5)
            ax.text(-0.12, floor, 'no score', ha='right', va='center', fontsize=7, color=INK)
        hide_spines(ax, ('top', 'right', 'left', 'bottom'))
        ax.yaxis.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.yaxis.get_gridlines()[0].set_visible(False)                   # replaced by the dashed chance line
        ax.axhline(0.5, color='#6e6e6e', lw=0.6, ls=(0, (4, 2.5)), zorder=1)
        ax.text(-0.12, 1.03, f'({"abcd"[p]}) {title}', transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5,
                color=INK)
    save(fig, out, 'fig_prompt')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='figures')
    folder = Path(ap.parse_args().out)
    folder.mkdir(parents=True, exist_ok=True)
    roc_figure(folder)
    radar_figure(folder)
    box_figure(folder, 'fig_loc', True)
    box_figure(folder, 'fig_loc_all', False)
    prompt_figure(folder)
