"""Incomplete data: missing answers, images, and prompts."""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cxrbench import score

EXAMPLES = Path(__file__).resolve().parent.parent / 'examples'
SHORT = '{"p_pneumonia_opacity": %s, "p_pneumothorax": %s}'


def rsna(n):
    return [{'id': str(i), 'source': 'rsna', 'main': True, 'adult': True, 'opacity': int(i < n // 2), 'view': 'AP',
             'rsna_class': 'Lung Opacity' if i < n // 2 else 'Normal'} for i in range(n)]


def opacity(values):
    return {str(i): {'opacity': v} for i, v in enumerate(values)}


def run(tmp_path, images, answers, classifiers=None):
    (tmp_path / 'images.json').write_text(json.dumps(images))
    (tmp_path / 'answers.jsonl').write_text(''.join(json.dumps(a) + '\n' for a in answers))
    if classifiers:
        (tmp_path / 'classifiers.csv').write_text(classifiers)
    score.main(['--data', str(tmp_path), '--out', str(tmp_path / 'out'), '--workers', '2'])
    return json.loads((tmp_path / 'out/results.json').read_text())['main']


def test_report_needs_readable_answers_in_both_classes():
    images = rsna(40)[18:]                      # 2 positive and 20 negative images
    answers = {m['id']: {'opacity': 0} for m in images if not m['opacity']}
    e = score.score_report(images, answers)['rsna']
    assert e['coverage'] > 0.9 and not e['evaluable'] and 'sensitivity' not in e


def test_size_group_needs_readable_answers():
    def image(i, source, side=0):
        return {'id': str(i), 'source': source, 'pneumothorax': 0, 'airspace_opacity': i % 2,
                'reference': np.ones((side, side), bool)}
    images = [image(0, 'ptx498', 50)] + [image(i, 'ptx498', 150) for i in range(1, 20)]
    images += [image(i, 'nih') for i in range(20, 40)]
    e = score.score_prompt(images, {str(i): {'pneumothorax': i % 7 / 7} for i in range(1, 40)}, 'short')['ptx498']
    assert e['evaluable'] and e['by_size']['small'] == {'n': 1, 'evaluable': False} and e['by_size']['medium']['evaluable']


def test_repeat():
    images = rsna(10)
    scores = opacity([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0])
    assert score.compare_repeat(images, scores, scores)['spearman'] == pytest.approx(1)
    assert not score.compare_repeat(images, scores, opacity([None] * 10))['evaluable']
    assert not score.compare_repeat(images, scores, opacity([0.5] * 8 + [None] * 2))['evaluable']
    assert score.compare_repeat(images, scores, opacity([0.5] * 10))['spearman'] is None
    assert 'diff' not in score.compare_repeat(images[:5], scores, scores)


def test_route_counts_missing_answers():
    images, scores = rsna(10), opacity([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0])
    assert score.compare_route(images, scores, scores, 'short')['rsna']['diff'] == 0
    e = score.compare_route(images, opacity([0.9] * 8), scores, 'short')
    assert not e['rsna']['evaluable'] and e['median_output_tokens_main'] is None


def test_one_source_and_empty_cells(tmp_path):
    images = [{**m, 'id': int(m['id']), 'boxes': [[0, 0, 200, 200]] * m['opacity']} for m in rsna(10)]
    answers = [{'model': 'astra', 'prompt': 'short', 'id': m['id'], 'text': SHORT % (m['id'] / 10, 0)} for m in images]
    answers += [{'model': 'astra', 'prompt': 'long', 'id': m['id'], 'text':
                 json.dumps({'findings': [{'label': 'Pneumonia', 'p_present': m['id'] / 10, 'boxes': []}]})} for m in images]
    cells = 'id,model,opacity,pneumonia,pneumothorax\n' + ''.join(f'{i},densenet_mimic,{i / 10},,0.1\n' for i in range(10))
    main = run(tmp_path, images, answers, cells)
    assert main['prompt_change']['by_type']['frontier']['median'] == 0 and main['rsna_tests'] == {}
    assert main['scores']['densenet_mimic']['classifier']['rsna']['coverage'] == 1


def test_long_prompt_alone(tmp_path):
    images = [m for m in json.loads((EXAMPLES / 'images.json').read_text()) if m['source'] == 'kermany']
    main = run(tmp_path, images, [{'model': 'astra', 'prompt': 'long', 'id': m['id'], 'text': '{}'} for m in images])
    assert main['scores']['astra']['long']['kermany']['coverage'] == 0


def test_positive_image_without_boxes(tmp_path):
    with pytest.raises(ValueError, match='needs boxes'):
        run(tmp_path, rsna(4), [])


def test_ids_must_be_unique(tmp_path):
    images = [{'id': i, 'source': 'kermany', 'main': True, 'adult': True, 'pneumonia': int(i == 1)} for i in (1, '1')]
    with pytest.raises(ValueError, match='unique'):
        run(tmp_path, images, [])


def test_no_change_between_prompts():
    scores = {k: {p: {'rsna': {'evaluable': True, 'auroc': 0.8, 'coverage': 1, 'n': 10}} for p in ('short', 'long')}
              for k in ('astra', 'fable')}
    answers = {k: {'long': {'n': 1, 'cut_off': 0, 'median_output_tokens': None}} for k in scores}
    e = score.compare_prompts(scores, answers)['by_type']['frontier']
    assert e['median'] == 0 and e['wilcoxon_p'] is None


def test_repeat_ranks_unreadable_answers_worst():
    images, scores = rsna(20), [1 - i / 20 for i in range(20)]
    e = score.compare_repeat(images, opacity(scores), opacity([None] + scores[1:]))
    assert e['n'] == 20 and e['n_readable'] == 19 and e['spearman'] == pytest.approx(1)
    assert e['auroc_first'] == 1 and e['auroc_second'] == 0.9


def test_duplicate_answers(tmp_path):
    answer = {'model': 'astra', 'prompt': 'short', 'id': 'a', 'text': SHORT % (1, 0)}
    images = [{'id': 'a', 'source': 'kermany', 'main': True, 'adult': True, 'pneumonia': 1}]
    with pytest.raises(ValueError, match='one line per image'):
        run(tmp_path, images, [answer, answer])
    row = 'a,densenet_mimic,1,1,1\n'
    with pytest.raises(ValueError, match='one line per image'):
        run(tmp_path, images, [answer], 'id,model,opacity,pneumonia,pneumothorax\n' + row + row)


def test_nih_sensitivity_needs_readable_answers():
    images = [{'id': str(i), 'source': 'ptx498' if i < 10 else 'nih', 'pneumothorax': int(i < 20), 'airspace_opacity': i % 2,
               'reference': np.ones((9, 9), bool)} for i in range(40)]
    scores = {str(i): {'pneumothorax': i % 7 / 7} for i in range(40)}
    assert 'nih_sensitivity' in score.score_prompt(images, scores, 'short')['ptx498']
    del scores['10']
    assert 'nih_sensitivity' in score.score_prompt(images, scores, 'short')['ptx498']      # 9 of 10 are enough
    del scores['11']
    e = score.score_prompt(images, scores, 'short')['ptx498']
    assert e['evaluable'] and 'nih_sensitivity' not in e


def test_holm_without_a_p_value():
    images = rsna(10)
    right, wrong = opacity([1] * 5 + [0] * 5), opacity([0] * 5 + [1] * 5)
    runs = {('main', k, p): right if k == 'astra' else wrong for k, p in
            (('astra', 'short'), ('densenet_chexpert', 'classifier'), ('densenet_mimic', 'classifier'),
             ('medgemma15_4b', 'short'), ('medgemma_27b', 'short'))}
    e = score.rsna_tests(images, runs, ['astra'])['chexpert_densenet']['astra - densenet_chexpert']
    assert e['diff'] == 1 and e['p'] is None and 'p_holm' not in e


def test_99_percent_limit_is_exact():
    def mean(*counts):
        return score.mean_coverage({t: {'coverage': k / n, 'n': n} for t, (k, n) in zip(score.TASKS, counts)})
    assert mean((388, 400), (240, 240), (240, 240)) == Fraction(99, 100)
    assert mean((391, 399), (210, 211), (210, 211), (189, 191)) < Fraction(99, 100)
