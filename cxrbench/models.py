"""The models of the study in the order of the tables."""
from collections import namedtuple

# params: total parameters in billions, None if not published. overlap: the training data include, or may include,
# large sets of ChestX-ray14, RSNA, or Kermany images.
Model = namedtuple('Model', 'name type family year params overlap', defaults=[False])

TYPES = {'frontier': 'Frontier VLMs', 'medical': 'Open medical VLMs', 'general': 'Open general VLMs',
         'classifier': 'Trained classifiers'}
PROMPTED = ['frontier', 'medical', 'general']                                   # types that answered the two prompts

MODELS = {
    'fable': Model('Claude Fable 5.2', 'frontier', 'Claude', 2026, None),
    'astra': Model('GPT-6.2 Astra', 'frontier', 'GPT', 2026, None),
    'astra63': Model('GPT-6.3 Astra', 'frontier', 'GPT', 2026, None),
    'gemini': Model('Gemini 4 Neon', 'frontier', 'Gemini', 2026, None),
    'medgemma1_4b': Model('MedGemma 1 4B', 'medical', 'MedGemma', 2025, 4.3),
    'medgemma15_4b': Model('MedGemma 1.5 4B', 'medical', 'MedGemma', 2026, 4.3),
    'medgemma_27b': Model('MedGemma 27B', 'medical', 'MedGemma', 2025, 27.4),
    'medgemma2_e4b': Model('MedGemma 2 E4B', 'medical', 'MedGemma', 2026, 8.0),
    'medgemma2_26b': Model('MedGemma 2 26B-A4B', 'medical', 'MedGemma', 2026, 25.8),
    'lingshu_7b': Model('Lingshu 7B', 'medical', 'Lingshu', 2025, 8.3, True),
    'lingshu_32b': Model('Lingshu 32B', 'medical', 'Lingshu', 2025, 33.5, True),
    'huatuo2_8b': Model('HuatuoGPT-Vision 2 8B', 'medical', 'HuatuoGPT', 2026, 8.8),
    'huatuo2_27b': Model('HuatuoGPT-Vision 2 27B', 'medical', 'HuatuoGPT', 2026, 27.8),
    'hulu_7b': Model('Hulu-Med 7B', 'medical', 'Hulu-Med', 2025, 8.0, True),
    'hulu_32b': Model('Hulu-Med 32B', 'medical', 'Hulu-Med', 2025, 33.2, True),
    'sagemed': Model('Sage-Med-Preview', 'medical', 'Sage-Med', 2026, 35.3),
    'chexone': Model('CheXOne', 'medical', 'CheXOne', 2026, 4.1, True),
    'chexagent2': Model('CheXagent-2 3B', 'medical', 'CheXagent', 2024, 3.1, True),
    'maira2': Model('MAIRA-2', 'medical', 'MAIRA', 2024, 6.9, True),
    'gemma3_4b': Model('Gemma 3 4B', 'general', 'Gemma', 2025, 4.3),
    'gemma3_27b': Model('Gemma 3 27B', 'general', 'Gemma', 2025, 27.4),
    'gemma4_e4b': Model('Gemma 4 E4B', 'general', 'Gemma', 2026, 8.0),
    'gemma4_26b': Model('Gemma 4 26B-A4B', 'general', 'Gemma', 2026, 25.8),
    'gemma4_31b': Model('Gemma 4 31B', 'general', 'Gemma', 2026, 31.3),
    'qwen25vl_7b': Model('Qwen2.5-VL 7B', 'general', 'Qwen', 2025, 8.3),
    'qwen25vl_32b': Model('Qwen2.5-VL 32B', 'general', 'Qwen', 2025, 33.5),
    'qwen3vl_8b': Model('Qwen3-VL 8B', 'general', 'Qwen', 2025, 8.8),
    'qwen36_27b': Model('Qwen3.6 27B', 'general', 'Qwen', 2026, 27.8),
    'qwen4_35b': Model('Qwen4 35B-A3B', 'general', 'Qwen', 2026, 56.8),
    'internvl35_38b': Model('InternVL3.5 38B', 'general', 'InternVL', 2025, 38.4),
    'kimi_k31': Model('Kimi K3.1 Pro', 'general', 'Kimi', 2026, 2800),
    'hy4': Model('Hy4', 'general', 'Hy', 2026, 774),
    'ling32': Model('Ling 3.2 Flash', 'general', 'Ling', 2026, 560),
    'deepseek_v41': Model('DeepSeek V4.1 Flash', 'general', 'DeepSeek', 2026, 763),
    'inkling2': Model('Inkling 2 Small', 'general', 'Inkling', 2026, 594),
    'densenet_chexpert': Model('DenseNet-121 (CheXpert)', 'classifier', 'DenseNet', 2022, 0.007),
    'densenet_mimic': Model('DenseNet-121 (MIMIC-CXR)', 'classifier', 'DenseNet', 2022, 0.007),
}
FRONTIER = ['fable', 'astra', 'gemini']                                         # the frontier VLMs of the main analysis
HOSTED = ['kimi_k31', 'hy4', 'ling32', 'deepseek_v41', 'inkling2']              # the five largest open VLMs


def of_type(kind):
    """Models of one type that answered our prompts, without GPT-6.3 Astra (appendix only)."""
    return [k for k, m in MODELS.items() if m.type == kind and k not in ('astra63', 'maira2')]
