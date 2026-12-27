"""Findings in the grounded reports of MAIRA-2, which answers neither prompt.

Each mention of a finding is judged on its own. It is negative if the fixed rules read a negation for it, or if a
nodule, mass, granuloma or calcification is named in the same phrase as an opacity. Otherwise it is positive, also
when it is uncertain. A report is positive for a finding if any mention is positive. The README lists wordings that
the rules read wrongly.
"""
import re

from .parse import CANVAS, valid_box


def rx(pattern):
    return re.compile(pattern, re.I)


TERMS = {'opacity': [rx(t) for t in ('opacit', 'opacification', 'consolidat', 'infiltrat', 'pneumoni',
                                     'air ?space (?:disease|opacit|process)')],
         'pneumothorax': [rx('pneumothora')]}
# a nodule, mass, or calcification in the same noun phrase ('nodular opacity') is not a lung opacity
EXCLUDED = {'opacity': [rx(t) for t in ('nodul', r'\bmass\b', r'\bgranuloma', 'calcifi')], 'pneumothorax': []}
CLAUSE = rx(r'[.;]|\bbut\b|\bhowever\b|\balthough\b|\bwhereas\b')
PHRASE = rx(r',|\band\b|\bor\b|\bwith\b|\bplus\b')
NEGATION = rx(r'\b(?:no|not|without|negative for|free of|absence of|no evidence of|resolution of|clear of)\b')
NO_CHANGE = rx(r'\b(?:no|without)\s+(?:\w+\s+){0,2}?'
               r'(?:change|increase|decrease|worsening|improvement|enlargement)\b')      # reports a present finding
SCOPE_END = rx(r'\b(?:but|however|although|though|except|whereas|while|which)\b'
               r'|(?:,|\band\b|\bwith\b)\s+(?:a |an |the )?(?:new|newly|increas|worsen|develop)|\bthere (?:is|are)\b')
NEGATED_AFTER = rx(r'^\w*\W*(?:(?:is|are|was|were|has been|have been|has|have)\s+)?(?:now\s+|completely\s+)?'
                   r'(?:not seen|not identified|not present|not visualized|not demonstrated|absent|resolved|ruled out'
                   r'|excluded)\b')
WINDOW = 8                                      # words over which a negation applies


def mention_positive(clause, mention, finding):
    before, after = clause[:mention.start()], clause[mention.end():]
    phrase = PHRASE.split(before)[-1] + mention.group(0)
    if any(x.search(phrase) for x in EXCLUDED[finding]):
        return False
    before = NO_CHANGE.sub(' ', before)
    negations = list(NEGATION.finditer(before))
    if negations:
        between = before[negations[-1].end():]
        if len(between.split()) <= WINDOW and not SCOPE_END.search(between):
            return False
    return not NEGATED_AFTER.match(after)


def text_positive(text, finding):
    return any(mention_positive(clause, m, finding) for clause in CLAUSE.split(text or '')
               for term in TERMS[finding] for m in term.finditer(clause))


def parse_report(findings):
    """findings: [{'text': ..., 'boxes': [[x0, y0, x1, y1], ...]}] with coordinates as fractions of the image side.
    Gives a decision (1 or 0) and boxes per finding. A report without text is unreadable."""
    if not isinstance(findings, list) or not any(str(f.get('text') or '').strip() for f in findings):
        return {'opacity': None, 'pneumothorax': None, 'opacity_boxes': [], 'pneumothorax_boxes': []}
    out = {}
    for finding in TERMS:
        positive = [f for f in findings if text_positive(f.get('text'), finding)]
        scaled = [[v * CANVAS for v in b] for f in positive for b in f.get('boxes') or []]
        out[finding] = float(bool(positive))
        out[f'{finding}_boxes'] = [b for b in scaled if valid_box(b)]
    return out
