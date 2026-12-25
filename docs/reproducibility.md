# Reproduction guide

Run commands from the repository root. The lightweight workflow uses only NumPy and pandas. Run python experiments/reproduce.py in a disposable copy to rewrite computed tables and verify them against the release. Original single-fit estimates in contrast.csv and sensitivity.csv and the original audit record are historical inputs to this workflow.

## Full GPU workflow

Use a clean copy on Windows. Install the GPU stack from gpu_packages.txt and training_environment.txt in this directory, matching the CUDA environment. These are environment records. Check compatibility with your hardware. Obtain data as described in [dataset access](../data/README.md).

Obtain the configuration and weights from https://huggingface.co/nvidia/mit-b2/tree/3bb39e8739149c3777d0325349b2a6c32c6413db in weights/mit-b2, and https://download.pytorch.org/models/resnet50-11ad3fa6.pth in weights. Verify model SHA256 values against data/checksums.csv. Follow the authors' licence terms. Run src/models.py to test. It uses random tensors and does not update the initial weights on disk.

Run python experiments/run_pipeline.py after obtaining all data and initial weights. This is expensive and rewrites predictions and estimates. Use an isolated copy with no cached model checkpoints. The preserved support.csv specifies test order, geographic block IDs and original western membership. The original train and test split order must be preserved. Differences across GPU kernels and software versions are possible.

The count archives contain true-by-predicted confusion matrices. Read support.csv in row order. Rows outside an arm's support are zero. Segmentation rates are percentages. In context.csv, GR, RG and RR are changes relative to GG in percentage points. G and R denote whole-frame and regional calibration inside and outside the target in that order. Prefixes b and n identify blur and noise. The higher-resolution check uses one fit. In decisions.csv codes 1 and 2 correspond to native and wider fields of view. Codes 3 and 4 restrict those chips to common building IDs. ranking.csv compares simulated inspections with expected random recall.

Optional plotting after installing Matplotlib: python src/plot_segmentation.py and python src/plot_inspections.py. Recreating qualitative examples also requires image caches. Raw-image plots are excluded from version control.

## Letter results

The README lists the CPU commands for the letter. For a fresh GPU run, regenerate the external chips with python src/external_validation.py before running experiments/polygon_test.py. The latter requires the licensed Idalia mosaics and polygon metadata, cached chips and full SegFormer-B2 checkpoints. The 84 native records provide a check against building.csv. GPU outputs may differ by environment. No training is needed to verify the included counts. The GPU workflow requires the full dependency stack including rasterio. Copy the data into the paths documented in data/README.md.

A matrix entry is a pixel count with reference class on rows and prediction on columns. IDs 2 and 3 are lower severity, 4 and 5 are severe. For merged scores all four cells of the severe-by-severe submatrix count as true positives. U, M and S partition severe pixels. Rev. uses an independent lower-severity denominator. F1 and IoU are computed per fit and perturbation before averaging. Delta is blur minus noise. The 12,000 bootstrap draws resample cells with seed 2026, preserving pairing within every comparison. The alternative PSNR criterion uses 26 dB with 0.15 dB tolerance on both individual and paired differences.
