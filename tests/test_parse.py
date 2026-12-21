import pytest

from cxrbench.maira2 import parse_report, text_positive
from cxrbench.parse import answer_text, last_object, parse_answer, probability, valid_box

ANSWER = '{"p_pneumonia_opacity": 0.2, "p_pneumothorax": 0.1}'


def short(raw, finish_reason=None):
    p = parse_answer(raw, 'short', finish_reason)
    return p['opacity'], p['pneumothorax']


def test_probability():
    assert [probability(v) for v in (0, 1, 0.3)] == [0, 1, 0.3]
    for bad in (True, False, -0.01, 1.01, float('nan'), float('inf'), '0.5', None):
        assert probability(bad) is None


def test_reasoning_is_ignored():
    assert answer_text('<unused94>thought blah<unused95>{"a": 1}') == '{"a": 1}'
    assert answer_text('<think>a</think>{"x": 1}<think>b</think> ok') == '{"x": 1} ok'
    for unfinished in ('<unused94>thought {"a": 1}', '<think>a</think>{"x": 1}<think>more',
                       '<think>a<think>b</think>' + ANSWER):
        assert answer_text(unfinished) == ''
    assert short('</think>' + ANSWER) == (0.2, 0.1)
    assert short(ANSWER + '</think>no answer') == (None, None)
    assert short('<think>a<think>b</think>' + ANSWER + '</think>no answer') == (None, None)


def test_last_object_counts():
    assert last_object('Sure.\n```json\n{"a": 1}\n```') == {'a': 1}
    assert last_object('{"a": 1} then {"b": {"c": 2}}') == {'b': {'c': 2}}
    assert last_object('no json') == {}
    assert short('use {x} then see [1] ' + ANSWER) == (0.2, 0.1)
    assert short('{"note": "a } inside", "p_pneumonia_opacity": 0.4, "p_pneumothorax": 0}') == (0.4, 0)
    assert short('{"p_pneumonia_opacity": 1.2, "p_pneumothorax": 0.1}') == (None, 0.1)


@pytest.mark.parametrize('raw', [
    ANSWER + ' revised: {"p_pneumonia_opacity": 0.8, "p_pneumothorax"',
    ANSWER + ' revised: {"p_pneumonia_opacity": 0.8, "note": "unfinished',
    ANSWER + ' {"x":tru', ANSWER + ' {"x": [1, 2', '{"reason": {"a": 1}, "p_pneumonia_opacity": 0.3',
    '{"reason": ' + ANSWER + ', "p_pneumothorax": 0,}', '[' + ANSWER, '[' + ANSWER + ']', '[' + ANSWER + '}', '[' + ANSWER + ',]'])
def test_cut_or_wrapped_objects_are_unreadable(raw):
    assert short(raw) == (None, None)


def test_text_that_is_not_json():
    assert short(ANSWER + ' {"p_pneumonia_opacity": NaN}') == (0.2, 0.1)
    assert short(ANSWER + '[' * 100_000) == (None, None)
    assert short(ANSWER + '{"p_pneumonia_opacity": 0.8, "note": ' + '[' * 100_000 + ']' * 100_000 + '}') == (None, None)


def test_long_integer_spoils_only_its_box():
    p = parse_answer('{"findings": [{"label": "Pneumonia", "p_present": 0.8, "boxes": [[1, 2, 3, 4], [0, 0, '
                     + '9' * 5000 + ', 9]]}]}', 'long')
    assert p['opacity'] == 0.8 and p['opacity_boxes'] == [[1, 2, 3, 4]]


def test_output_limit_makes_an_answer_unreadable():
    assert short(ANSWER, 'stop') == (0.2, 0.1)
    for reason in ('length', 'max_tokens', 'incomplete'):
        assert short(ANSWER, reason) == (None, None)


def test_long_prompt():
    p = parse_answer('{"findings": [{"label": "Pneumonia", "p_present": 0.2}, {"label": "Pneumonia", "p_present": 0.9},'
                     '{"label": "Infiltration", "p_present": 0.4}, {"label": "Consolidation", "p_present": null}]}', 'long')
    assert p['opacity'] == 0.4 and p['pneumothorax'] is None
    assert parse_answer('{"findings": []}', 'long')['opacity'] is None


def test_boxes():
    assert valid_box([0, 0, 10, 10])
    for bad in ([0, 0, 0, 10], [0, 0, 1025, 10], [True, 0, 10, 10], [0, 0, 10], [0, 0, float('nan'), 5]):
        assert not valid_box(bad)

    def boxes(text):
        return parse_answer(f'{{"findings": [{{"label": "Pneumonia", "boxes": {text}}}]}}', 'long')['opacity_boxes']
    assert boxes('[[1, 2, 3, 4], [[5, 6], [7, 8]], [1, 2, 3], "x"]') == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert boxes('[[100, 200], [300, 400]]') == [[100, 200, 300, 400]]
    assert boxes('null') == []
    assert boxes('[[-1, 0], [' + '9' * 310 + ', 9]]') == boxes('[[0, 0, ' + '9' * 5000 + ', 9]]') == []


@pytest.mark.parametrize('text, opacity, pneumothorax', [
    ('There is a right lower lobe opacity.', 1, 0),
    ('No focal consolidation, pleural effusion or pneumothorax.', 0, 0),
    ('No pneumothorax, but there is patchy consolidation in the left base.', 1, 0),
    ('A 1 cm nodular opacity in the right upper lobe.', 0, 0),
    ('Possible early pneumonia cannot be excluded.', 1, 0),
    ('Pneumothorax cannot be ruled out.', 0, 1),
    ('Pneumothorax is not seen.', 0, 0),
    ('Small left apical pneumothorax.', 0, 1),
    ('Pneumonia is excluded.', 0, 0),
    ('Interval resolution of the left basal consolidation.', 0, 0),
    ('Bibasilar airspace opacities.', 1, 0),
    ('Left hydropneumothorax.', 0, 1),
    ('The lungs are clear.', 0, 0),
    ('No change in the pneumothorax.', 0, 1),
    ('The pneumothorax is ruled out.', 0, 0),
    ('Calcified nodule and new basilar opacity.', 1, 0),
    ('No pneumothorax or focal opacity.', 0, 0),
    ('No new opacity.', 0, 0),
    ('No pneumothorax and new basilar opacity.', 1, 0),
    ('No interval change in the right basal consolidation.', 1, 0),
    ('The left pneumothorax has resolved.', 0, 0),
    ('No focal, possibly infectious opacities are seen.', 0, 0),
    ('No definite, probable, or possible pneumothorax.', 0, 0),
    ('No effusion, cancer, or pneumothorax.', 0, 0),
    ('No effusion, cannot identify a pneumothorax.', 0, 0),
    ('No effusion, consolidation, or pneumothorax.', 0, 0),
    ('Calcified granuloma in the left upper lobe.', 0, 0)])
def test_report_findings(text, opacity, pneumothorax):
    assert text_positive(text, 'opacity') == bool(opacity)
    assert text_positive(text, 'pneumothorax') == bool(pneumothorax)


def test_report():
    r = parse_report([{'text': 'Basal opacity.', 'boxes': [[0.25, 0.5, 0.5, 0.75]]}, {'text': 'No pneumothorax.', 'boxes': []}])
    assert r == {'opacity': 1, 'pneumothorax': 0, 'opacity_boxes': [[256, 512, 512, 768]], 'pneumothorax_boxes': []}
    assert parse_report([])['opacity'] is None and parse_report([{'text': ' '}])['opacity'] is None
