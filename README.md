# ADAPT-Slide

ADAPT-Slide is a test-time adaptation framework for continual model merging in whole-slide image (WSI) analysis. It extends the MergeSlide inference pipeline by adapting the merged slide aggregator at test time while keeping the continual merging structure stable.

Only LayerNorm affine parameters in the TITAN slide aggregator are updated. Other merged weights, merge coefficients, class-aware prompts, and the text encoder remain frozen.

## Requirements

Install the runtime stack used by this repo:

```text
numpy
pandas
scipy
scikit-learn
h5py
tqdm
omegaconf
torch
torchvision
transformers
matplotlib
seaborn
tensorboard
```

See `requirements.txt` for the full list.

## Dataset

The experiments use six TCGA WSI tasks:

- TCGA-BRCA
- TCGA-RCC
- TCGA-NSCLC
- TCGA-ESCA
- TCGA-TGCT
- TCGA-CESC

The IND setting adds CAMELYON17, HEROHE, BRACS, and UBC-OCEAN. The OOD setting adds CAMELYON17 and HEROHE.

The WSI preprocessing and feature preparation pipeline follows the notebook:

```text
notebooks/WSI_processing.ipynb
```

This notebook documents how WSIs are prepared before running finetuning, merging, and inference in this project.

## Implementation

The implementation contains three main stages:

1. **Task-specific finetuning**: train one slide-level model per task.
2. **Continual model merging**: merge task-specific models into a unified model following the MergeSlide-style continual merging protocol.
3. **Test-time adaptation**: predict directly across all seen classes. Adapt LayerNorm affine parameters by minimizing class entropy on low-entropy sub-bags, with an L2 penalty toward the merged checkpoint.

The Class-IL entrypoints are `eval_mergeslide.py` (baseline) and `eval_adapt_slide.py` (with adaptation). The experiment scripts below write per-fold results and aggregate metrics:

```bash
bash scripts/extended_tasks/run_ood8_forward_gpu1.sh all
bash scripts/extended_tasks/run_ind10_continual_gpu3.sh
bash scripts/extended_tasks/run_ind10_reverse.sh all
```

## Method Summary

ADAPT-Slide uses:

- confidence-filtered sub-bag selection;
- class-level entropy minimization;
- anchored regularization toward pre-TTA LayerNorm parameters;
- continual adaptation across slides by default.

The core research setting keeps adaptation lightweight and localized to normalization parameters, which reduces the risk of disrupting the merged model while improving robustness under domain shift.

## Acknowledgement

This project builds on the original MergeSlide codebase:

- https://github.com/caodoanh2001/MergeSlide

The slide aggregator and visual-language backbone follow TITAN:

- https://github.com/mahmoodlab/TITAN
