# Frontier vision-language models on chest X-rays

Code and results for the paper "Frontier vision-language models match specialised models on chest X-rays and locate findings better" ([arXiv:2612.33094](https://arxiv.org/abs/2612.33094)).

The repository contains the two prompts, the code that reads and scores the model answers, and the results behind the tables and figures. It contains no radiographs, image identifiers, labels or model answers from the study. The files in `examples` are made up.

## Install

```
pip install ".[figures,test]"
pytest
```

Python 3.10 or later is required. Scoring needs only NumPy and SciPy.

## Rebuild the tables and figures

```
python scripts/make_tables.py --out tables
python scripts/make_figures.py --out figures
```

Both scripts read only the `results` folder. The figures use the font Liberation Sans if it is installed. The LaTeX tables need the package `booktabs` and this macro for the intervals:

```
\newcommand{\ci}[2]{\,{\scriptsize[#1, #2]}}
```

| Paper | File | Input |
|---|---|---|
| Main results | `main_auroc.tex` | `results.json`: main, scores, short |
| Main results of the 34 models with an AUROC on every task | `app_main_full.tex` | same |
| Main results with confidence intervals | `app_main_ci.tex` | same |
| Coverage | `app_coverage.tex` | `results.json`: main, scores |
| Long prompt | `app_long.tex` | `results.json`: main, scores, long |
| Without the system instruction | `app_snosys.tex` | `results.json`: main, scores, short_no_system |
| NIH adults | `app_adult.tex` | `results.json`: adult, scores, short |
| Localisation | `app_localization.tex` | `results.json`: main, localisation |
| Shuffled-box control | `app_shuffled.tex` | `results.json`: main, localisation, shuffled |
| Output tokens and cost | `cost.tex` | `cost.json` |
| ROC curves | `fig_roc` | `roc_points.json`, `results.json` |
| Localisation gain | `fig_loc`, `fig_loc_all` | `results.json`: main, localisation |
| Short versus long prompt | `fig_prompt` | `results.json`: main, scores |
| Radar chart | `fig_radar` | `results.json`: main, scores and localisation |

The following numbers in the text are in the `main` part of `results.json`:

| Numbers | Entry |
|---|---|
| Tests on RSNA with Holm-adjusted p-values | `rsna_tests` |
| Change from the short to the long prompt, effect of the system instruction | `prompt_change`. Entries with `99_percent_readable` cover the models whose long-prompt coverage, averaged over the tasks with images, is at least 99%, and that have an AUROC under both prompts for at least one task. The summaries by model type leave out GPT-6.3 Astra. |
| Thresholds, specificity and sensitivity on NIH, sensitivity by pneumothorax size | `scores`, model, prompt, `ptx498` |
| RSNA opacity against normal images and against other abnormalities | `scores`, model, prompt, `rsna_vs_normal` and `rsna_vs_other_abnormal` |
| Decisions in the reports of MAIRA-2 | `scores`, `maira2` |
| Repeated queries | `repeat` |
| Second runs through the API or the CLI (second run minus main run). For GPT-6.2 Astra with the short prompt on the 144 Kermany images of the API rerun, both runs used the API. | `access_route` |
| Answers that reached the output limit, median output tokens | `answers` |

`results.json` holds unrounded values, and the ROC points are rounded to five decimals. The token medians in `answers` cover the images of their set (1,000 in `main`), those in `access_route` cover the images in each comparison, and those in `cost.json` cover all 1,002 images. The Holm correction is applied separately to the three comparisons with each classifier and the six with the two MedGemma models. `cxrbench/models.py` lists the models and the names used for them in the files.

The repository does not rebuild the study design figure, the figure with example radiographs, and the tables that describe the models and their training data. `cost.json` stores medians and totals only, and the token counts and prices of single answers are not included. The input token counts quoted in the paper and the cost reported by the Claude CLI are not included either.

## Score your own answers

```
python -m cxrbench.score --data examples --out scored
```

This writes `scored/results.json` and `scored/roc_points.json` in the format of the files in `results`. The table and figure scripts always read `results`, not this output.

The files in `examples` are made up and show the format. The data folder holds:

- `images.json`: a list with one entry per image. Every entry has a unique `id`, `source` (`rsna`, `nih`, `ptx498`, or `kermany`), and `main` and `adult`, which say whether the image belongs to the main set and to the set with NIH adults only. The other fields depend on the source:
  - `rsna`: `opacity` (0 or 1), `rsna_class` (`Lung Opacity`, `Normal`, or `No Lung Opacity / Not Normal`), `view`, and `boxes` for positive images
  - `nih`: `pneumothorax` and `airspace_opacity` (0 or 1)
  - `kermany`: `pneumonia` (0 or 1)
  - `ptx498`: `site` (hospital)
- `masks.npz`: one boolean array of 1024 x 1024 pixels per PTX-498 image, named by its `id`
- `answers.jsonl`: one answer per line with `model`, `prompt` (`short`, `long`, or `short_no_system`), `id`, `text`, `finish_reason`, and `output_tokens`. A missing line counts as an unreadable answer, so leave out a model and prompt that did not run on all images. MAIRA-2 answers have the prompt `own_report` and, instead of `text`, a list `findings` with the `text` and `boxes` of each finding as fractions of the image side. An optional field `run` marks a second run: `repeat` for repeated queries, or the name of another access route. A second run is compared on the images that have a line in it, so write an unreadable answer as a line with an empty `text`.
- `classifiers.csv` (optional): the columns `id`, `model`, `opacity`, `pneumonia`, and `pneumothorax` with the outputs of the trained classifiers. An empty cell counts as unreadable.

Models must be listed in `cxrbench/models.py`. All boxes are `[x0, y0, x1, y1]`, in pixels of the 1024 x 1024 image except for MAIRA-2. The order of the images matters for the bootstrap, because the resamples are drawn by position.

## Prompts

`prompts/short.txt` and `prompts/long.txt` are sent as user text after the image, and `prompts/system.txt` is the system instruction. The appendix of the paper describes how each model was run. The code that queried the models is not included.

## Images

The images come from four public datasets, which have their own terms: [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) with expert labels, the [RSNA Pneumonia Detection Challenge](https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018), [PTX-498](https://doi.org/10.5281/zenodo.8266529), and the paediatric set of [Kermany et al.](https://doi.org/10.1016/j.cell.2018.02.010). The main set has 1,000 frontal radiographs:

- **RSNA, 400 images:** 200 with lung opacity, 100 normal, and 100 with other abnormalities, matched by view. Patients with expert NIH labels are excluded.
- **NIH, 240 images:** 80 with and 160 without pneumothorax, matched by view, from the test set with expert labels. The adult analysis removes five patients younger than 18 and adds two adults without pneumothorax.
- **PTX-498, 160 images:** all with pneumothorax, sampled in proportion to the number of images at each of the three hospitals.
- **Kermany, 200 images:** 100 with pneumonia and 100 normal, from the official test split.

One image per patient is used wherever the dataset identifies patients. The images are 8-bit greyscale with 1024 x 1024 pixels. Kermany images are resized with their proportions kept and padded with black. The list of selected images is not included.

## Scoring rules

- An answer is read from its last complete top-level JSON object outside reasoning blocks (`<think>` and `<unused94>`). An object inside an array or inside a malformed object does not count, and a bracket that is never closed, or nesting too deep for Python's JSON reader, makes the whole answer unreadable. Probabilities must be JSON numbers, not strings, and an object with `NaN` or `Infinity` is malformed. If a finding is listed twice, the first entry counts. A box is `[x0, y0, x1, y1]` or `[[x0, y0], [x1, y1]]`, and boxes outside the image or without area are ignored.
- An answer is unreadable if it reaches the output limit (`finish_reason` is `length`, `max_tokens`, or `incomplete`, whatever its cause) or gives no probability between 0 and 1 for the task. An unreadable answer gets the worst possible rank.
- A score is reported only if at least 90% of the answers are readable. For MAIRA-2 this holds for the positive and the negative images separately, and for the sensitivity by pneumothorax size within each size.
- Under the long prompt, the opacity score is the highest probability given for pneumonia, consolidation, or infiltration.
- PTX-498 sensitivity uses the lowest threshold with at least 90% specificity on the NIH images without pneumothorax. The bootstrap sets this threshold again in every draw. The 90% rule applies to the PTX-498 images and to the NIH images without pneumothorax. A draw in which no threshold reaches 90% specificity counts as a sensitivity of 0. The NIH sensitivity at the same threshold also needs 90% readable answers and counts an unreadable answer as a miss.
- Boxes are merged into one region per image before the IoU is computed. An image without a box has an IoU of 0. Boxes count even if the probability in the same answer is unreadable, unless the answer reached the output limit.
- Confidence intervals use 2,000 bootstrap draws within each class. On RSNA, the normal images and the images with other abnormalities are drawn separately. If the estimated variance of an AUROC difference is zero, the paired test gives a p-value of 1 for a difference of zero and no p-value otherwise. The bootstrap and the shuffled-box control with its 200 permutations use the seed 20261201. The shuffled-box control moves boxes only within a view or hospital, so it leaves out a view or hospital with a single image.
- Repeated queries: an unreadable answer gets the worst rank in the AUROC and is left out of the other measures.
- The findings in the reports of MAIRA-2 are matched by fixed text rules, which do not cover every wording. For example, `Pneumothorax is no longer seen` is read as present, and `No effusion, possible small pneumothorax` and `No effusion, cannot exclude a small pneumothorax` as absent.

## Citation

```
@misc{zhou2026frontier,
  title  = {Frontier vision-language models match specialised models on chest X-rays and locate findings better},
  author = {Zhou, Yijun and Hoefler, Torsten and Helgason, Benedikt},
  year   = {2026},
  eprint = {2612.33094},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2612.33094}
}
```

## Acknowledgements

This research was conducted at the Singapore-ETH Centre and is supported by the National Research Foundation, Prime Minister's Office, Singapore under its CREATE programme. Part of the API costs was covered by credits from OpenAI and Anthropic that came with paid subscriptions. Google provided six months of complimentary access to Antigravity through its scientific research programme; we used Gemini through the Antigravity CLI, not the Gemini API. None of the three companies was involved in the study design, analysis or writing.

## Licence

The code and results are released under the MIT licence. The datasets keep their own terms.
