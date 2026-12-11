<div align="center">

# IndicDLP DocLayout-YOLO

[![Hugging Face model card](https://img.shields.io/badge/Hugging%20Face-model%20card-yellow?logo=huggingface)](https://huggingface.co/Ramkan7/indicdlp-doclayout-yolo/tree/main)

[Hugging Face model card](https://huggingface.co/Ramkan7/indicdlp-doclayout-yolo/tree/main) | [Results](#results-in-the-saved-run) | [Training approach](#training-approach) | [Training setup](#training-setup-and-recorded-recipe)

</div>
 
This repo fine-tunes DocLayout-YOLO to find page regions in a selected subset of IndicDLP. It keeps documents from eight groups: acts and rules, brochures, forms, newspapers, manuals, notices, novels, and syllabi.

The model predicts layout boxes and one of IndicDLP's 42 layout labels. IndicDLP has no separate FIR category, so this is not an FIR classifier or text-recognition model. It may be useful as a layout starting point for similar forms, but FIR-specific quality needs a separately labelled FIR evaluation set.

## Results in the saved run

The pretrained zero-shot checkpoint still needs a validation run on this same split; those baseline values are not present in the saved artifacts.

| Fine-tuned validation checkpoint | Epoch | Precision | Recall | mAP50 | mAP50-95 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best checkpoint | 16 | 0.6614 | 0.5915 | 0.6170 | 0.4219 | 0.5877 |
| Last logged | 23 | 0.6792 | 0.6013 | 0.6268 | 0.4142 | 0.6014 |

The available W&B-linked export contains validation records for epochs 1-23. The run arguments set a maximum of 150 epochs. No held-out test metrics are present in the local export. The [model card](hf_model_release/README.md) includes the command for a comparable zero-shot baseline.

![Training losses and validation scores by epoch. The dashed line marks the best checkpoint.](hf_model_release/assets/training_curves.png)

Per-class metrics for every logged epoch are in [`hf_model_release/per_class_validation.csv`](hf_model_release/per_class_validation.csv); the detailed per-class chart is kept in the [model card](hf_model_release/README.md). [View the W&B run](https://forge.coreweave.com/wandb/New_103/indicdlp-doclayout/runs/4gqvs90f).

## Training approach

1. **Stream only the selected document groups.** `scripts/download_selected_indicdlp.py` reads the pinned IndicDLP Parquet data and saves matching pages. It preserves the official train, validation, and test splits; it does not keep the full dataset or raw Parquet shards.
2. **Start from DocLayout-YOLO pretraining.** The run started from the DocSynth300K pretrained YOLOv10m DocLayout checkpoint, then fine-tuned its layout detector on the filtered IndicDLP data.
3. **Validate throughout training.** The trainer validated at each epoch, logged train losses, validation metrics, and learning rates to W&B, and saved `best.pt`, `last.pt`, and periodic checkpoints.
4. **Keep test evaluation separate.** The test command evaluates a selected checkpoint after training choices are fixed. Those test results are not in the saved run export currently available here.

This repo also supports document-group cross-validation. The saved run summarized above is a single training run, not a completed five-fold cross-validation result.

## Training setup and recorded recipe

| Item | Saved run |
| --- | --- |
| GPU | One NVIDIA RTX A6000, 48 GB; launched on physical GPU 1 and exposed to the process as device 0 |
| Model | YOLOv10m DocLayout, initialized from DocSynth300K pretrained weights |
| Input size | 1280 px |
| Batch size | 4 |
| Precision | FP32 (`amp: false`) |
| Optimizer | AdamW; initial learning rate `2e-4`; cosine schedule; weight decay `5e-4` |
| Warmup | 5 epochs |
| Epoch limit / early-stop patience | 150 / 30 |
| Data loader | 8 workers; no image cache |
| Random seed | 42; deterministic mode enabled |
| Augmentation | No flips, mosaic, or mixup; mild rotation, translation, scale, and brightness changes |
| Detection cap | 1000 boxes per page |
| Dataset labels | 42 official IndicDLP layout classes, zero-based category IDs |

The epoch-23 validation report contains 120,846 annotated region boxes across the 42 classes. The selected dataset revision is `7f23f6d8569dd6336534dd9700259b9843ecab5e`.

## Set up on the training server

The A6000 guide has the full environment and credential notes. The basic setup uses Python 3.11, PyTorch 2.5.1, and torchvision 0.20.1 for compatibility with the upstream checkpoint loader:

```bash
python3.11 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[train]'
```

Put `HF_TOKEN`, `WANDB_API_KEY`, and optionally `WANDB_PROJECT` in the server environment or the repo's local `.env`. The code reads credentials without printing them. Accept the IndicDLP dataset access gate for the HF account tied to `HF_TOKEN` first.

## Prepare and train

If the selected dataset is already prepared on the server, reuse it and skip the download. Otherwise, stream the selected pages into a new folder:

```bash
python scripts/download_selected_indicdlp.py --output data/indicdlp_selected_v2
```

To launch on physical GPU 1, expose it as logical device 0 and start the FP32 run:

```bash
CUDA_VISIBLE_DEVICES=1 python train_indicdlp.py train \
  --data data/indicdlp_selected_v2 \
  --config configs/training/a6000.yaml \
  --device 0 --batch 4 --no-amp \
  --name selected_a6000_gpu1 --wandb online \
  --wandb-project indicdlp-doclayout
```

The saved `args.yaml` is the source of truth for the run summarized above; the command is an example of how to launch the same kind of single-GPU run. Use `--resume runs/indicdlp/<run-name>/weights/last.pt` to resume a compatible interrupted run.

## Repository map

- `src/indicdlp/data/` - bounded HF streaming, annotation conversion, split preparation, and grouped folds.
- `src/indicdlp/engine/` - model loading, training, and cross-validation orchestration.
- `src/indicdlp/evaluation/` - validation/test reports, metrics, and per-class summaries.
- `src/indicdlp/tracking/` - W&B authentication, epoch logging, and report artifacts.
- `configs/` - selected data groups and A6000 training recipes; see [`configs/README.md`](configs/README.md).
- `scripts/` - data downloader, prediction helper, metric export, and HF publishing tools.
- `docs/` - server setup, streaming behavior, and validation workflow.

For the CLI reference and grouped cross-validation workflow, see [`docs/server-a6000.md`](docs/server-a6000.md). The Hub-ready card and metric bundle are under [`hf_model_release/`](hf_model_release/README.md).
