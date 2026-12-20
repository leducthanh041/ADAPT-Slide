# ADAPT-Slide

ADAPT-Slide adapts a single merged model at test time for whole-slide image (WSI) classification. The benchmark covers **10 datasets**, **3 model merging methods**, and **3 evaluation settings**, each evaluated over 10 folds.

## Datasets and task order

Each dataset defines one task. The numbers below indicate the merge order, starting at 1. Class counts refer to task-specific labels, even when datasets share a tissue type.

| Dataset | Classification task | Classes | IND forward | IND reverse | OOD forward |
|---|---|---:|---:|---:|---:|
| CAMELYON17 | Lymph node metastasis category | 4 | 1 | 10 | 1 |
| HEROHE | Breast cancer HER2 status | 2 | 2 | 9 | 2 |
| BRACS | Breast lesion classification | 7 | 3 | 8 | N/A |
| UBC-OCEAN | Ovarian carcinoma subtype (WSIs only) | 5 | 4 | 7 | N/A |
| TCGA-BRCA | Breast carcinoma subtype | 2 | 5 | 6 | 3 |
| TCGA-RCC | Renal cell carcinoma subtype | 3 | 6 | 5 | 4 |
| TCGA-NSCLC | Non-small cell lung cancer subtype | 2 | 7 | 4 | 5 |
| TCGA-ESCA | Esophageal carcinoma subtype | 2 | 8 | 3 | 6 |
| TCGA-TGCT | Testicular germ cell tumor subtype | 2 | 9 | 2 | 7 |
| TCGA-CESC | Cervical carcinoma subtype | 2 | 10 | 1 | 8 |

- **In-distribution (IND):** 10 tasks, 31 classes. Forward and reverse use the same datasets in opposite orders.
- **Out-of-distribution (OOD):** 8 tasks, 19 classes. Evaluation uses cross-site splits in forward order.

## Foundation models

| Model | Status | Slide representation |
|---|---|---|
| [TITAN](https://github.com/mahmoodlab/TITAN) | Implemented | Transformer slide aggregator with class-aware text embeddings for Class-IL |
| [FEATHER](https://github.com/mahmoodlab/MIL-Lab) | Planned | Attention-based multiple instance learning (ABMIL) aggregator |

The released evaluation scripts target TITAN. FEATHER is a planned experiment, not a selectable backend.

## Model merging

Fine-tune one model per task, then merge the checkpoints in the selected order. ADAPT-Slide operates on the resulting backbone without changing the merge coefficients.

| Method | Implementation | Evaluation scripts |
|---|---|---|
| MergeSlide | [merge.py](merge.py) | [Extended tasks](scripts/extended_tasks/) |
| DOP | [merge_baselines.py](merge_baselines.py) | [DOP + ADAPT-Slide](scripts/merging_baselines/run_dop_adapt.sh) |
| NUFILT | [merge_baselines.py](merge_baselines.py) | [NUFILT + ADAPT-Slide](scripts/merging_baselines/run_nufilt_adapt.sh) |

## Test-time adaptation

For each WSI, sample up to 400 patches without replacement. If the initial class entropy reaches the configured threshold, reuse that same sample for every update. Minimize class entropy with an L2 penalty toward the merged LayerNorm parameters. Only LayerNorm scales and biases in the slide aggregator are trainable. No augmented sub-bags are generated.

- **[Class-IL](eval_adapt_slide.py):** Predict among all seen classes without a task ID. LayerNorm parameters and optimizer state carry across task boundaries within the stream.
- **[Task-IL](eval_taskil_adapt_slide.py):** Use the known task ID to select a frozen local head. Apply online prior correction when normalized entropy reaches the prior gate. Restore the merged backbone and reset the optimizer and prior at each task boundary.

The [IND](configs/ind/) and [OOD](configs/ood/) directories contain LayerNorm settings and separate prior configurations. **The supplied prior parameters were selected using test labels.** Treat those Task-IL results as exploratory. For held-out evaluation, select parameters on validation data before testing.

## Running the experiments

Install the dependencies in [requirements.txt](requirements.txt) and prepare patch features and coordinates using the [WSI processing notebook](notebooks/WSI_processing.ipynb). Configure dataset and checkpoint paths for your environment before running from the repository root.

For a single IND forward Class-IL fold with a prepared MergeSlide checkpoint:

```bash
export BENCHMARK_ROOT=/path/to/benchmark/dataset
python -u tools/run_classil_with_pt_features.py \
  --entrypoint eval_adapt_slide.py \
  --setting ind --order forward --benchmark-root "$BENCHMARK_ROOT" \
  --fold-start 0 --fold-end 1 --output-dir logs/example_ind_forward
```

For Task-IL across all three methods and settings, first verify that the merged checkpoints, mapped task heads, and baseline summaries are available:

```bash
CHECK_ONLY=1 bash scripts/extended_tasks/run_taskil_adapt_slide.sh
GPU=0 bash scripts/extended_tasks/run_taskil_adapt_slide.sh
```

Task-IL results are written under `logs/{10_tasks,8_tasks}/<setting>/task_il/adapt_slide/<method>/`.

## Acknowledgments

This project builds on [MergeSlide](https://github.com/caodoanh2001/MergeSlide) and [TITAN](https://github.com/mahmoodlab/TITAN).
