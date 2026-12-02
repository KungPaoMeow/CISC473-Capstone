# Lightweight Degradation-Conditioned Super-Resolution

## Queen's University - CISC 473 Fall 2026 Capstone
Authors: John Li, Ewan Byrne, Kieran Green

## Overview

We investigate degradation conditioning for 4x single-image super-resolution under a 500,000-generator-parameter budget. The models use feature-wise linear modulation (FiLM) to adapt reconstruction to image degradation.

| Model | Conditioning | Generator parameters |
|---|---|---:|
| RRDBCond (small) | Learned Fourier-spectrum embedding | 257,788 |
| RRDBCond | Learned Fourier-spectrum embedding | 434,110 |
| RRDBExplicitCond | Known degradation parameters | 363,342 |
| BSRNCond | Per-block FiLM using degradation parameters | 352,400 |
| FSRCNNCond (small / large) | Known degradation parameters | 47,704 / 114,584 |

Parameter counts exclude external degradation predictors. RRDB variants add a spatial correction branch to the reconstruction output. Explicit conditioning uses blur sigma, noise level and JPEG quality; oracle evaluation supplies the known values rather than predictions.

## Setup

From the repository root (Linux/WSL, CUDA-enabled PyTorch):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If needed, install a compatible PyTorch/torchvision pair from https://pytorch.org/get-started/locally/. Use the BasicSR implementation included in this repository.

## Datasets

Use the supplied dataset bundle if available, or download [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and the benchmark datasets linked by [EDSR](https://github.com/sanghyun-son/EDSR-PyTorch). Arrange them as follows:

```text
datasets/
  Set5/GTmod4/
  Set5/LRbicx4/
  Set14/GTmod4/
  Set14/LRbicx4/
  urban100/GTmod4/
  DIV2K_train_HR/
  DIV2K_train_LR_bicubic/X4/
  DIV2K_valid_HR/
  DIV2K_valid_LR_bicubic/X4/
```

DIV2K is needed for training and FSRCNN experiments, not the main pretrained benchmarks.

## Reproduce main benchmark results

```bash
bash benchmark_all.sh
```

This evaluates RRDBCond, RRDBExplicitCond, BSRNCond and Real-ESRGAN using the committed YAML configurations and checkpoints under `final/`. No checkpoint downloads or retraining are required. Logs (PSNR/SSIM) and reconstructed images are saved to `results/<experiment_name>/`. Previously saved results are under `final/results/`.

For CPU evaluation, set `num_gpu: 0` in the benchmark YAMLs.

## Additional experiments

- **RRDB correction ablation:** temporarily replace `return out + 0.2 * correction` with `return out` in `basicsr/archs/rrdb_cond_arch.py` and `basicsr/archs/RRDB_explicit_cond_arch.py`. Run the corresponding benchmark YAMLs with distinct experiment names, then restore the original code.
- **FSRCNN:** run `python -m src.upscaler.train --help` for training and validation options. The FSRCNN experiments use a separate pipeline and are not included in `benchmark_all.sh`.
- **Training:** configurations are in `basicsr/options/train/`; run `python -m basicsr.train -opt <config.yml>` after checking initialization and resume paths.


## Acknowledgements

This work builds on BasicSR, ESRGAN, Real-ESRGAN, BSRN, FSRCNN and FiLM. See the accompanying project report for references and detailed experimental analysis.