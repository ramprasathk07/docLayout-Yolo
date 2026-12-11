# Configuration files

The YAML files under this folder keep dataset selection and training settings separate from the Python code. Choose a config with `--config`; command-line options such as `--batch` override the matching YAML value for that run.

## Dataset selection

[`data/selected.yaml`](data/selected.yaml) tells the streaming downloader which IndicDLP pages to keep. It pins the dataset revision and lists the eight included groups: acts and rules, brochures, forms, newspapers, manuals, notices, novels, and syllabi. It also records the annotation format and download limits, so a later run can use the same source and selection.

The `max_train`, `max_val`, and `max_test` values are `0`, meaning no page-count cap. The downloader still streams the source and applies the `max_transfer_mib` and `max_group_mib` limits; it does not mirror every source shard locally. Set the page caps to small positive numbers when making a quick smoke-test dataset.

Example:

```bash
python scripts/download_selected_indicdlp.py --selection-config configs/data/selected.yaml \
  --output data/indicdlp_selected
```

## Training recipes

All three recipes are for one A6000 and use the same AdamW optimizer, cosine learning-rate schedule, deterministic seed, and mild augmentations. Flips, mosaic, and mixup are disabled to preserve document orientation and page layout. The main differences are input resolution and mixed-precision behavior.

| File | Use it when | Main settings |
| --- | --- | --- |
| [`training/a6000.yaml`](training/a6000.yaml) | Starting a standard A6000 training run. | 1280 px input, batch 8, AMP disabled. |
| [`training/a6000_fp32.yaml`](training/a6000_fp32.yaml) | You want an explicit full-precision run, for example to avoid the upstream AMP-check download issue. | Same 1280 px and batch 8 recipe, with `amp: false`. |
| [`training/a6000_highres.yaml`](training/a6000_highres.yaml) | Small layout regions need more pixels and the GPU has enough memory. | 1600 px input, batch 8, AMP enabled. Check VRAM use with a short run before committing to a full job. |

The recipes allow up to 150 epochs and stop early after 30 epochs without improvement. They save periodic checkpoints every 10 epochs. W&B tracking is enabled online under the `indicdlp-doclayout` project; set `WANDB_API_KEY` in the environment before training.

Example on physical GPU 1 (made visible to the process as device 0):

```bash
CUDA_VISIBLE_DEVICES=1 python train_indicdlp.py train \
  --data data/indicdlp_selected \
  --config configs/training/a6000_fp32.yaml \
  --device 0 --wandb online
```

Use the FP32 recipe as the compatibility-oriented starting point. The high-resolution recipe uses more memory, and AMP behavior depends on the installed PyTorch and upstream DocLayout-YOLO versions.
