# Evaluating AI Reliability in UAV-Based Building Damage Assessment for Disaster Resilience and Emergency Response

[Rafiul Azim Jowarder](https://orcid.org/0009-0004-2331-4472) · Lamar University  
Sheryll Jerez and Yanli Zhang · Stephen F. Austin State University

Evaluating the reliability of AI-based building damage assessment using UAV imagery for disaster resilience and emergency response. Includes reproducible experiments on semantic segmentation, contextual vulnerability, geographic generalization, and cross-disaster validation using RescueNet and CRASAR-U-DROIDs.

How often does a damage map lose a building label, and how often does it assign a lower severity? This repository examines those errors on Hurricane Michael UAV imagery and tests frozen SegFormer models on known Hurricane Idalia footprints.

## Reproduce the statistical results

Use a fresh Python environment and run these commands from the repository root. The first command installs the analysis dependencies. The second recomputes eight tables from published intermediate counts and checks exact numerical agreement. No GPU or imagery download is required.

~~~sh
python -m pip install -r requirements.txt
python experiments/reproduce.py
~~~

## Findings

Mean intersection over union (%) across three fits on 450 Michael images at global SSIM 0.85 for the two degraded inputs.

| Model | Clean | Blur | Noise |
|---|---:|---:|---:|
| SegFormer-B2 | 63.67 | 61.01 | 58.92 |
| U-Net | 61.32 | 51.28 | 46.23 |
| DeepLabV3+ | 61.10 | 53.45 | 44.61 |

The primary downgrade contrast was inconclusive. Changing only the surroundings altered some pixel predictions. The spatial intervals for the outside-only contrast included zero for all three architectures. None of the 28 severe Idalia footprints switched omission status in that comparison. A simulated review of 138 of 687 known footprints found 13 severe cases by mean severe probability. These are experimental results from two hurricanes. Field impact has not been evaluated.

![Simulated inspections of Idalia footprints](figures/inspection_prioritization.png)

## Explore

- [Methods and analysis chronology](docs/methodology.md)
- [Full reproduction and file definitions](docs/reproducibility.md)
- [Dataset sources and attribution](data/README.md)
- [Source code](src/) and [experiment entry points](experiments/)
- [Segmentation](results/segmentation/), [geographic](results/geographic/), [contextual](results/contextual/) and [external validation](results/external_validation/) results

## Citation and rights

Use [CITATION.cff](CITATION.cff) for citation metadata. The [MIT license](LICENSE) covers original software. Third-party materials and dataset-derived records retain their applicable terms. AI assistance was used for experimental design, implementation, analysis and documentation.
