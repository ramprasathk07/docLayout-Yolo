---
pipeline_tag: object-detection
tags:
  - document-layout-analysis
  - document-understanding
  - doclayout-yolo
  - indicdlp
datasets:
  - ai4bharat/indicdlp
base_model: juliozhao/DocLayout-YOLO-DocSynth300K-pretrain
---

# IndicDLP DocLayout-YOLO

This is a YOLOv10m DocLayout checkpoint fine-tuned on a selected subset of IndicDLP. It detects page-layout regions such as headings, paragraphs, tables, figures, lists, and other elements from the dataset’s 42-class label set.

The training subset covers acts and rules, brochures, forms, newspapers, manuals, notices, novels, and syllabi. IndicDLP does not provide a separate FIR category. These document types are related layout data; this model should not be described as trained or evaluated specifically for FIRs.

## Results

The table below is from the validation metrics logged for W&B run [`selected_a6000_gpu16`](https://forge.coreweave.com/wandb/New_103/indicdlp-doclayout/runs/4gqvs90f). The local run export contains epochs 1–23; training arguments specified a maximum of 150 epochs. “Best” is the saved best checkpoint at epoch 16, selected by validation fitness. The last logged validation was epoch 23.

| Validation checkpoint | Epoch | Precision | Recall | mAP50 | mAP75 | mAP50–95 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrained zero-shot baseline | — | — | — | — | — | — | Not evaluated |
| Best fine-tuned checkpoint | 16 | 0.6614 | 0.5915 | 0.6170 | 0.4721 | 0.4219 | 0.5877 |
| Last logged fine-tuning validation | 23 | 0.6792 | 0.6013 | 0.6268 | 0.4719 | 0.4142 | 0.6014 |

The pretrained model was not evaluated separately on this validation split in the available run artifacts. The baseline row will be populated from a zero-shot evaluation of the starting checkpoint on the same validation data. A separate held-out test evaluation is also not present in the available run export.

To measure a comparable zero-shot baseline on the same validation split, run this on the training server and re-export the card:

```bash
python train_indicdlp.py evaluate --split val --data data/indicdlp_selected_v2 \
  --weights hf://juliozhao/DocLayout-YOLO-DocSynth300K-pretrain/doclayout_yolo_docsynth300k_imgsz1600.pt \
  --device 0 --imgsz 1280 --batch 4 --workers 8 --wandb disabled \
  --name pretrained_baseline --report-dir reports/indicdlp_pretrained_baseline
python scripts/package_model_release.py \
  --baseline-report reports/indicdlp_pretrained_baseline/metrics.json
```

![Training and validation metrics across the 23 logged epochs](assets/training_curves.png)

Per-class validation metrics are available in [`per_class_validation.csv`](per_class_validation.csv), covering all 42 classes for each logged epoch. The chart below summarizes class mAP at epoch 23.

![Per-class validation mAP at epoch 23](assets/per_class_map_epoch23.png)

The normalized aggregate log is [`training_metrics.csv`](training_metrics.csv). Raw per-epoch callback records are included in [`epoch_metrics/`](epoch_metrics/) for audit and additional charting.

## Training details

| Setting | Value |
| --- | --- |
| Architecture | YOLOv10m DocLayout |
| Starting weights | `juliozhao/DocLayout-YOLO-DocSynth300K-pretrain` |
| Dataset | `ai4bharat/indicdlp`, revision `7f23f6d8569dd6336534dd9700259b9843ecab5e` |
| Selected document groups | Acts and rules, brochures, forms, newspapers, manuals, notices, novels, syllabi |
| Labels | 42 official IndicDLP layout classes; category IDs converted using zero-based indexing |
| Input size | 1280 px |
| Batch size | 4 |
| Optimizer | AdamW |
| Initial learning rate | 0.0002 |
| Precision | FP32 (`amp: false`) |
| Seed | 42 |
| Configured maximum | 150 epochs; 23 epochs appear in the local run export |
| Validation | Every epoch; official validation split |

The data pipeline streams selected rows from the gated dataset and writes only matching pages. The model release contains weights and metric files, not IndicDLP images. Users need authorized access to the source dataset to reproduce training.

## Intended use and limits

Use the model to propose layout boxes for pages resembling the selected IndicDLP document types. It predicts layout categories and boxes; it does not transcribe text, extract FIR fields, identify a document as an FIR, or verify legal records. Handwriting, scans, scripts, and page formats that differ from the training data may reduce accuracy. Review predictions before using them in a workflow.

## Inference

The checkpoint is a DocLayout-YOLO `.pt` training checkpoint. Load it with the compatible `doclayout_yolo` package and the checkpoint-loading requirements for the upstream fork:

```python
from doclayout_yolo import YOLOv10

model = YOLOv10("best.pt")
results = model.predict(
    source="page.jpg",
    imgsz=1280,
    conf=0.20,
    max_det=1000,
    device="0",
    save=True,
)
```

## Files in this release

- `best.pt`: selected best validation checkpoint.
- `training_metrics.csv`: aggregate train, validation, and learning-rate metrics for all locally exported epochs.
- `per_class_validation.csv`: per-class metrics at every locally exported validation epoch.
- `epoch_metrics/`: detailed per-class and aggregate JSON records from each epoch.
- `assets/`: charts generated from those metric records.
- `metrics_summary.json`: checkpoint digest, best epoch, latest epoch, and run provenance.

## Data, weights, and license notes

The source dataset and starting checkpoint have their own access and licensing terms. The upstream DocLayout-YOLO repository is marked AGPL-3.0, but that alone does not establish redistribution rights for all training data or the base checkpoint. Review the upstream terms before redistributing or deploying this fine-tuned checkpoint. No separate license is declared for this artifact.

## Acknowledgments

- [IndicDLP dataset](https://huggingface.co/datasets/ai4bharat/indicdlp)
- [DocLayout-YOLO source](https://github.com/opendatalab/DocLayout-YOLO)
- [DocSynth300K pretrained weights](https://huggingface.co/juliozhao/DocLayout-YOLO-DocSynth300K-pretrain)
