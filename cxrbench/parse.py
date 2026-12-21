"""Turn a model answer into probabilities and boxes. One rule for all models that answer the two prompts."""
import json
import math

CANVAS = 1024                                   # side of the image and of the box coordinate system, in pixels
OPACITY_FINDINGS = ('Pneumonia', 'Consolidation', 'Infiltration')
CUT_OFF = {'length', 'max_tokens', 'incomplete'}      # finish reasons of an answer that reached its output limit
REASONING = [('<unused94>', '<unused95>'), ('<think>', '</think>')]


def not_json(constant):
    raise ValueError(f'{constant} is not JSON')


def integer(digits):
    return int(digits) if len(digits) < 400 else float(digits)      # longer ones become infinite, not an error


DECODER = json.JSONDecoder(parse_constant=not_json, parse_int=integer)      # NaN and Infinity are malformed


def answer_text(raw):
    """Text outside every reasoning block. A block that never closes gives '' (unreadable)."""
    text = raw if isinstance(raw, str) else ''
    for start, end in REASONING:
        if start not in text and end not in text:
            continue
        out, depth, i = [], 0, 0
        while i < len(text):
            if text.startswith(start, i):
                depth += 1
                i += len(start)
            elif text.startswith(end, i):
                if depth == 0:                  # the block was opened without a marker: drop all text before
                    out = []
                else:
                    depth -= 1
                i += len(end)
            else:
                if depth == 0:
                    out.append(text[i])
                i += 1
        if depth:
            return ''
        text = ''.join(out)
    return text


def closing(text, i):
    """Index after the bracket that closes text[i], or None if it is never closed or closed by the wrong type."""
    stack, in_string, escaped = [], False, False
    for k in range(i, len(text)):
        c = text[k]
        if in_string:
            if escaped:
                escaped = False
            elif c == '\\':
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c in '{[':
            stack.append('}' if c == '{' else ']')
        elif c in '}]':
            if not stack or stack.pop() != c:
                return None
            if not stack:
                return k + 1
    return None


def last_object(raw):
    """Last top-level JSON object of the answer, or {}. An object or array that is cut off makes it unreadable."""
    text = answer_text(raw)
    i, last = 0, {}
    while i < len(text):
        if text[i] not in '{[':
            i += 1
            continue
        try:
            value, end = DECODER.raw_decode(text, i)
        except RecursionError:                  # nested too deeply to read
            return {}
        except ValueError:
            end = closing(text, i)
            if end is None:
                return {}
            i = end                             # nothing inside a malformed object or array counts
            continue
        if isinstance(value, dict):
            last = value
        i = end
    return last


def number(v):
    return isinstance(v, int) and not isinstance(v, bool) or isinstance(v, float) and math.isfinite(v)


def probability(v):
    return float(v) if number(v) and 0 <= v <= 1 else None


def valid_box(b):
    """[x0, y0, x1, y1] inside the canvas with positive width and height."""
    return (isinstance(b, list) and len(b) == 4 and all(number(v) and 0 <= v <= CANVAS for v in b)
            and b[0] < b[2] and b[1] < b[3])


def corner_pair(b):
    """[[x0, y0], [x1, y1]]"""
    return isinstance(b, list) and len(b) == 2 and all(isinstance(c, list) and len(c) == 2 for c in b)


def boxes(findings, labels):
    """Valid boxes of the given findings. A box may also be written as a pair of corners."""
    out = []
    for label in labels:
        field = findings.get(label, {}).get('boxes')
        if corner_pair(field) and all(number(v) for c in field for v in c):
            field = [field]                     # the whole field is one pair of corners
        for b in field if isinstance(field, list) else []:
            b = b[0] + b[1] if corner_pair(b) else b
            if valid_box(b):
                out.append([float(v) for v in b])
    return out


def parse_short(raw):
    answer = last_object(raw)
    return {'opacity': probability(answer.get('p_pneumonia_opacity')),
            'pneumothorax': probability(answer.get('p_pneumothorax'))}


def parse_long(raw):
    """Opacity is the highest probability given for pneumonia, consolidation, or infiltration."""
    listed = last_object(raw).get('findings')
    findings = {}
    for f in listed if isinstance(listed, list) else []:
        if isinstance(f, dict) and isinstance(f.get('label'), str):
            findings.setdefault(f['label'], f)        # the first entry of a finding counts
    p = {label: probability(f.get('p_present')) for label, f in findings.items()}
    given = [p[label] for label in OPACITY_FINDINGS if p.get(label) is not None]
    return {'opacity': max(given) if given else None, 'pneumothorax': p.get('Pneumothorax'),
            'opacity_boxes': boxes(findings, OPACITY_FINDINGS), 'pneumothorax_boxes': boxes(findings, ['Pneumothorax'])}


def parse_answer(raw, prompt, finish_reason=None):
    """An answer that reached its output limit is unreadable."""
    raw = '' if finish_reason in CUT_OFF else raw
    return parse_long(raw) if prompt == 'long' else parse_short(raw)
