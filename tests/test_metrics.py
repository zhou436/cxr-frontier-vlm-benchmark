import math

import numpy as np

from cxrbench import metrics as m


def test_auroc():
    assert m.auroc([1, 0], [0.5, 0.5]) == 0.5
    assert m.auroc([1, 1, 0, 0], [0.9, 0.4, 0.4, 0.1]) == 3.5 / 4
    assert math.isnan(m.auroc([1, 1], [0.1, 0.2]))


def test_unreadable_answers_rank_worst():
    y = [1, 1, 0, 0]
    s = m.worst_rank(y, [None, 0.8, None, 0.2])
    assert s[0] < 0.2 and s[2] > 0.8
    assert m.auroc(y, s) == 0.25


def test_coverage_rule():
    y, strata = [1] * 10 + [0] * 10, [1] * 10 + [0] * 10
    scores = list(np.linspace(0, 1, 20))
    assert m.auroc_ci(y, [None] * 2 + scores[2:], strata)['evaluable']
    e = m.auroc_ci(y, [None] * 3 + scores[3:], strata)
    assert not e['evaluable'] and 'auroc' not in e


def test_bootstrap_equals_direct_resampling():
    rng = np.random.default_rng(0)
    y = np.repeat([1, 0, 0], 20)
    s = np.round(rng.normal(y, 1), 1)
    strata = np.repeat(['a', 'b', 'c'], 20)
    fast = m.bootstrap_auroc(y, s, strata)
    assert len(fast) == 2000
    assert all(a == m.auroc(y[i], s[i]) for a, i in zip(fast, m.resamples(strata)))


def test_delong_agrees_with_the_bootstrap():
    rng = np.random.default_rng(1)
    y = np.repeat([1, 0], 200)
    base = y + rng.normal(0, 1.2, 400)
    a, b = base + rng.normal(0, 0.6, 400), base + rng.normal(0, 0.9, 400)
    diff, p = m.delong(y, a, b)
    assert abs(diff - (m.auroc(y, a) - m.auroc(y, b))) < 1e-12
    se = np.std(m.bootstrap_auroc(y, a, y) - m.bootstrap_auroc(y, b, y))
    assert abs(math.erfc(abs(diff) / se / math.sqrt(2)) - p) < 0.05
    assert abs(m.delong(y, b, a)[0] + diff) < 1e-12 and abs(m.delong(y, b, a)[1] - p) < 1e-12
    assert m.delong(y, a, a) == (0, 1)
    assert m.delong([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], [0.1, 0.2, 0.8, 0.9]) == (1, None)      # no variance
    y = np.repeat([1, 0], 5000)
    a = np.r_[np.arange(5000) + 10_000, np.arange(5000)].astype(float)
    a[0], b = -0.5, a.copy()                                    # a ranks one positive below all negatives
    b[0] = 0                                                    # b ties it with the lowest negative
    diff, p = m.delong(y, a, b)
    assert diff < 0 and 0.1 < p < 0.5                           # a tiny variance is not zero


def test_holm():
    assert np.allclose(m.holm([0.01, 0.04]), [0.02, 0.04])
    assert np.allclose(m.holm([0.04, 0.01]), [0.04, 0.02])
    assert np.allclose(m.holm([0.03, 0.02]), [0.04, 0.04])


def test_threshold():
    t, specificity = m.threshold_at_specificity([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    assert (t, specificity) == (0.9, 0.9)
    assert m.sensitivity_above([0.95, 0.9, None, 0.91], t) == 0.5
    t, specificity = m.threshold_at_specificity([0.0] * 138 + [None] * 2)
    assert t == 0 and specificity == 138 / 140
    assert m.sensitivity_above([0.0, 0.01, 0.3, None], t) == 0.5
    assert m.threshold_at_specificity([0.1] * 9 + [None]) == (0.1, 0.9)
    assert m.threshold_at_specificity([0.1] * 8 + [None] * 2) == (None, None)


def test_iou():
    reference = m.box_mask([[0, 0, 100, 100]])
    assert m.iou([[0, 0, 100, 100]], reference) == 1
    assert m.iou([[0, 0, 50, 100]], reference) == 0.5
    assert m.iou([[0, 0, 50, 100], [50, 0, 100, 100], [0, 0, 80, 80]], reference) == 1      # boxes are merged
    assert m.iou([], reference) == 0


def test_shuffled_boxes():
    boxes = [[[100 * i, 0, 100 * i + 100, 100]] for i in range(8)]
    e = m.shuffled_boxes(boxes, [m.box_mask(b) for b in boxes], ['AP', 'PA'] * 4)
    assert e['observed'] == 1 and e['shuffled'] < 0.5 and e['p'] < 0.05
    same = [[[0, 0, 100, 100]]] * 8
    assert m.shuffled_boxes(same, [m.box_mask(b) for b in same], ['AP'] * 8)['p'] == 1


def test_shuffling_stays_within_groups():
    boxes = [[[0, 0, 100, 100]]] * 4 + [[[500, 500, 600, 600]]] * 4
    e = m.shuffled_boxes(boxes, [m.box_mask(b) for b in boxes], ['AP'] * 4 + ['PA'] * 4)
    assert e['observed'] == e['shuffled'] == 1
    assert m.shuffled_boxes(boxes[:2], [m.box_mask(b) for b in boxes[:2]], ['AP', 'PA']) is None

    one = [m.box_mask([[0, 0, 1, 1]])] * 4
    one[2] = m.box_mask([[0, 0, 3, 1]])
    assert m.shuffled_boxes([[[0, 0, 1, 1]]] * 4, one, ['AP', 'PA', 'AP', 'PA'])['p'] == 1      # ties despite rounding
    boxes = [[[0, 0, 256, 256]], [[0, 0, 257, 255]]]           # the swap is worse by 7e-12
    near = [m.box_mask([[0, 0, 513, 511]]), m.box_mask([[0, 0, 512, 512]])]
    assert 0.3 < m.shuffled_boxes(boxes, near, ['AP', 'AP'])['p'] < 0.7
    boxes = [[[0, 0, 128, 128]], [[0, 0, 127, 129]]] * 2        # worse by 2e-15 if both groups swap
    near = [m.box_mask([[0, 0, *b]]) for b in ((250, 252), (251, 251), (289, 218), (251, 251))]
    assert 0.35 < m.shuffled_boxes(boxes, near, ['AP', 'AP', 'PA', 'PA'])['p'] < 0.65       # 2 of 4 shuffles


def test_too_few_images_for_a_test():
    assert not m.auroc_difference([1, 1, 1], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [1, 1, 1])['evaluable']
    assert not m.auroc_difference([1, 0, 0], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [1, 0, 0])['evaluable']
