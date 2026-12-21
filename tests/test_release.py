"""The prompts, the example run, and the tables rebuilt from the stored results."""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHA256 = {'prompts/short.txt': '0c8b10b1cfe7c3299a15fa26768dc8a1085632bcacd0fd4fde9de6ac3ad9b0c2',
          'prompts/long.txt': '37e1ae3ac4e3d6143969eb60dda270910a42772dbf4fd2da3d0282ab53d1996f',
          'prompts/system.txt': 'c44e71045ad21bb481616ce893231300c5befa61a6b034ba8cecbdef4f8897e9'}
TABLES = {
    'main_auroc': 'b22584fd7db008a372fd285c4feda86859c62d68716471545b894f0f7fdc800f',
    'app_main_full': '0c933e8edcfa77c538eb507f3e22b0bf809c56a71d6be94e2cab136b72856d8a',
    'app_main_ci': '259e49302e149fba1c1c5f3000752df1259f23a694df26acf3ec44f41d0e3cec',
    'app_long': 'eebc42c26823cedb3ab6d36f928941887c589a6d39aeae02e7b4a75df32ce6d9',
    'app_snosys': 'f43e8839e8de0d1388b72130168f4b765b70a09623e664b9c5ba86e0c913e616',
    'app_adult': '3bc7e2ba76a37af4fe4cc3af7d5323f87c77d9b93ae847946e8d974aecade173',
    'app_coverage': 'adb93a8885537ea57888b4d559d21bc653c904377adce918034d334671501c40',
    'app_localization': 'a62ed53378fb292ac86d5e90751d77fdad65138ae2999e751b1379372af71e36',
    'app_shuffled': 'f4157a7a354a730bf16a239f7ac9c72901a99930ceb872c33c2581c05a7e17e9',
    'cost': '635acdcd4fb84e99f33fb339076546eb5814dc436f3f5645386a4c3987d2534a',
}


def test_prompts_are_verbatim():
    for name, digest in SHA256.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest


def test_tables_equal_the_paper():
    spec = importlib.util.spec_from_file_location('make_tables', ROOT / 'scripts/make_tables.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert {k: hashlib.sha256(v.encode()).hexdigest() for k, v in module.tables().items()} == TABLES


def test_roc_points_give_the_stored_auroc():
    scores = json.loads((ROOT / 'results/results.json').read_text())['main']['scores']
    stored = json.loads((ROOT / 'results/roc_points.json').read_text())
    for task in ('rsna', 'nih_pneumothorax', 'nih_airspace', 'kermany'):
        curves = stored[task]
        assert set(curves) == {k for k, e in scores.items()
                               if (e.get('classifier') or e.get('short') or {}).get(task, {}).get('evaluable')}
        for model, c in curves.items():
            area = sum((x1 - x0) * (y0 + y1) / 2 for x0, x1, y0, y1 in zip(c['fpr'], c['fpr'][1:], c['tpr'], c['tpr'][1:]))
            e = scores[model].get('classifier') or scores[model]['short']
            assert area == pytest.approx(e[task]['auroc'], abs=1e-4)


def test_example_run(tmp_path):
    subprocess.run([sys.executable, '-m', 'cxrbench.score', '--data', ROOT / 'examples', '--out', tmp_path, '--workers', '2'],
                   check=True)
    text = (tmp_path / 'results.json').read_text()
    main = json.loads(text)['main']
    assert set(main['scores']) == {'astra', 'medgemma15_4b', 'maira2', 'densenet_chexpert'}
    assert main['scores']['medgemma15_4b']['short']['kermany']['coverage'] == 7 / 8
    assert main['localisation']['astra']['rsna']['gain'] > 0 and main['repeat']['astra']['short']['n'] == 12
    assert not re.search(r'(rsna|nih|ptx498|kermany)-\d', text)
