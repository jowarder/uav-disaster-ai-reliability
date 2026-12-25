# Higher mean IoU, lower severe recall: an AI reliability audit of U.S. post-hurricane UAV damage mapping

Rafiul Azim Jowarder, Sheryll Jerez, Yanli Zhang and Md Shafikuzzaman

This repository contains analysis code and derived data for a UAV damage mapping study on Hurricane Michael (RescueNet) and Hurricane Idalia (CRASAR-U-DROIDs). The original SegFormer-B2 downgrade test was inconclusive. The subsequent comparisons below are exploratory.

## Main results

Blur minus noise in percentage points on 450 frames at global SSIM 0.85, averaged over three fits and four pairs. Limits use a paired 200 m spatial bootstrap with Bonferroni adjustment across the six contrasts.

| Model | Mean IoU | Severe recall |
|---|---:|---:|
| SegFormer-B2 | +1.94 [0.24, 3.60] | −3.34 [−7.27, 0.77] |
| U-Net | +5.46 [3.15, 7.76] | −14.87 [−19.72, −9.77] |
| DeepLabV3+ | +8.82 [6.35, 10.91] | −10.44 [−15.54, −6.46] |

![Differences in mean IoU and severe recall](figures/recall_contrast.png)

The reversal did not hold consistently for the western subset. At 500 m the adjusted SegFormer-B2 mIoU interval also crossed zero. The external audit involved 28 severe footprints in two scenes. Raising required building coverage from 25% to 75% increased omissions from 3 to 20. Inspection yields are simulations using known polygons.

## Reproduce the letter

Use a fresh environment from the repository root. The following CPU workflow uses included counts. It overwrites derived files, so run it in a copy.

~~~sh
python -m pip install -r requirements.txt
python experiments/reproduce.py
python experiments/reliability.py
python experiments/check_letter.py
python experiments/letter_figures.py
~~~

- Table 1 uses the first pair and clean scores in [rates.csv](results/segmentation/rates.csv). The original primary test and sensitivity results are archived in contrast.csv and sensitivity.csv in the same directory.
- Table 2 and Figures 1–2 use [contrasts.csv](results/reliability/contrasts.csv). Filter block 200 and sample four for four-pair estimates. The matched_ssim and matched_psnr rows use the first pair on the same 442 images. The west rows use 150 frames. Figures show percentage-point differences.
- Figure 3 uses [coverage.csv](results/reliability/coverage.csv) and [ranking.csv](results/external_validation/ranking.csv). Only mean and disagreement are plotted. Polygon sensitivity is summarised in [polygons.csv](results/reliability/polygons.csv).
- The original 2,000-draw intervals and the exploratory 12,000-draw intervals refer to different analyses. The latter use a multinomial spatial cell resample. Only the six four-pair contrasts receive adjustment within each grid size. Other limits are marginal. The analysis conditions on fitted models and observed perturbations.
- Diagnostic context edits and earlier exploratory analyses are retained for transparency. No field response outcomes were measured.

## Explore

- [Methods and analysis chronology](docs/methodology.md)
- [Full reproduction and file definitions](docs/reproducibility.md)
- [Dataset sources and attribution](data/README.md)
- [Source code](src/) and [experiment entry points](experiments/)
- [Segmentation](results/segmentation/), [geographic](results/geographic/), [contextual](results/contextual/) and [external validation](results/external_validation/) results

## Citation and rights

Use [CITATION.cff](CITATION.cff) for citation metadata. The [MIT license](LICENSE) covers original software. Third-party materials and dataset-derived records retain their applicable terms.

OpenAI ChatGPT was used to assist with scientific-programming code, Matplotlib plotting scripts and language editing of author-written text. The authors reviewed every output, verified all numerical and analytical results, and take full responsibility for the content.
