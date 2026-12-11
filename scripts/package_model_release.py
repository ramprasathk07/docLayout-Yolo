#!/usr/bin/env python3
"""Export local training logs, per-class metrics, and charts for the Hub card."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

PALETTE = {
    "surface": "#ffffff",
    "ink": "#191919",
    "muted": "#666666",
    "grid": "#e6e6e6",
    "blue": "#257de0",
    "orange": "#f47230",
    "green": "#269d86",
    "purple": "#8767b3",
}


def set_chart_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "axes.labelsize": 9,
            "axes.labelcolor": PALETTE["muted"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["ink"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.linewidth": 0.8,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": PALETTE["surface"],
            "axes.facecolor": PALETTE["surface"],
            "savefig.facecolor": PALETTE["surface"],
        }
    )


def polish_axis(axis, grid_axis="y") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis=grid_axis, alpha=0.85)
    axis.set_axisbelow(True)
    axis.tick_params(which="both", colors=PALETTE["muted"], labelsize=9)
    axis.spines["left"].set_color(PALETTE["grid"])
    axis.spines["bottom"].set_color(PALETTE["grid"])


def normalized_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [
            {str(key).strip(): str(value or "").strip() for key, value in row.items()}
            for row in reader
        ]
    return list(rows[0]) if rows else [], rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def epoch_records(run_dir: Path) -> list[tuple[int, dict]]:
    folder = run_dir / "reports" / "epochs"
    records = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("epoch"), int):
            records.append((data["epoch"], data))
    if not records:
        raise ValueError(f"No per-epoch W&B callback reports found in {folder}")
    return records


def class_metrics(records: list[tuple[int, dict]]) -> list[dict]:
    output = []
    metric_names = ("targets", "precision", "recall", "f1", "map50", "map75", "map50_95")
    for epoch, data in records:
        classes: dict[tuple[int, str], dict] = {}
        for key, value in data.items():
            parts = key.split("/")
            if len(parts) != 4 or parts[:2] != ["val", "classes"]:
                continue
            identifier, metric = parts[2], parts[3]
            if metric not in metric_names or "_" not in identifier:
                continue
            class_id_text, name = identifier.split("_", 1)
            try:
                class_id = int(class_id_text)
            except ValueError:
                continue
            classes.setdefault((class_id, name), {"epoch": epoch, "class_id": class_id, "class": name})[
                metric
            ] = value
        output.extend(classes[key] for key in sorted(classes))
    return output


def plot_curves(rows: list[dict[str, str]], best_epoch: int, destination: Path) -> None:
    set_chart_style()
    epochs = [int(float(row["epoch"])) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), facecolor=PALETTE["surface"])
    loss_axis, metric_axis = axes
    loss_specs = [
        ("train/box_om", "box · one-to-many", PALETTE["blue"]),
        ("train/cls_om", "class · one-to-many", PALETTE["orange"]),
        ("train/box_oo", "box · one-to-one", PALETTE["green"]),
        ("train/cls_oo", "class · one-to-one", PALETTE["purple"]),
    ]
    for key, label, color in loss_specs:
        values = [float(row[key]) for row in rows]
        loss_axis.plot(epochs, values, color=color, linewidth=1.8, label=f"{label} · {values[-1]:.2f}")
        loss_axis.plot(epochs[-1], values[-1], "o", ms=6, color=color, mec=PALETTE["surface"], mew=1.5)
    loss_axis.set_yscale("log")
    loss_axis.set_ylabel("loss · log scale", color=PALETTE["muted"], fontsize=9)
    loss_axis.set_title("Training loss", loc="left", color=PALETTE["ink"], fontsize=11)
    polish_axis(loss_axis)
    loss_axis.legend(loc="upper right", fontsize=8, labelcolor=PALETTE["muted"], frameon=False)

    metric_specs = [
        ("metrics/precision(B)", "precision", PALETTE["blue"], 10),
        ("metrics/recall(B)", "recall", PALETTE["orange"], -4),
        ("metrics/mAP50(B)", "mAP50", PALETTE["green"], 10),
        ("metrics/mAP50-95(B)", "mAP50-95", PALETTE["purple"], -6),
    ]
    for key, label, color, dy in metric_specs:
        values = [float(row[key]) for row in rows]
        metric_axis.plot(epochs, values, color=color, linewidth=1.8)
        metric_axis.annotate(
            f"{label}  {values[-1]:.3f}",
            (epochs[-1], values[-1]),
            xytext=(8, dy),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=PALETTE["ink"],
        )
        metric_axis.plot(epochs[-1], values[-1], "o", ms=6, color=color, mec=PALETTE["surface"], mew=1.5)
    metric_axis.set_ylim(0, 1)
    metric_axis.set_ylabel("score", color=PALETTE["muted"], fontsize=9)
    metric_axis.set_title("Validation metrics", loc="left", color=PALETTE["ink"], fontsize=11)
    polish_axis(metric_axis)

    for axis in axes:
        axis.axvline(best_epoch, color=PALETTE["muted"], linewidth=0.8, linestyle="--", alpha=0.65)
        axis.set_xlim(min(epochs), max(epochs) + 1.1)
        tick_values = sorted({round(epochs[0] + (epochs[-1] - epochs[0]) * i / 5) for i in range(6)})
        axis.set_xticks(tick_values)
        axis.set_xlabel("epoch", color=PALETTE["muted"], fontsize=9)
    metric_axis.annotate(
        f"best · {best_epoch}",
        (best_epoch, 1),
        xycoords=("data", "axes fraction"),
        xytext=(5, -8),
        textcoords="offset points",
        va="top",
        fontsize=8,
        color=PALETTE["muted"],
    )
    fig.tight_layout(w_pad=3.5)
    fig.savefig(destination, dpi=180, facecolor=PALETTE["surface"], bbox_inches="tight")
    plt.close(fig)


def plot_per_class(rows: list[dict], epoch: int, destination: Path) -> None:
    set_chart_style()
    current = sorted((row for row in rows if row["epoch"] == epoch), key=lambda row: float(row.get("map50_95", 0)))
    names = [str(row["class"]) for row in current]
    positions = list(range(len(current)))
    fig, ax = plt.subplots(figsize=(10.5, max(9, len(current) * 0.27)), facecolor=PALETTE["surface"])
    map50 = [float(row.get("map50", 0)) for row in current]
    map5095 = [float(row.get("map50_95", 0)) for row in current]
    for position, score50, score5095 in zip(positions, map50, map5095):
        ax.plot([score5095, score50], [position, position], color=PALETTE["grid"], linewidth=1.4, zorder=1)
    ax.scatter(map50, positions, s=28, color=PALETTE["blue"], label="mAP50", zorder=3, edgecolors="white", linewidths=0.6)
    ax.scatter(map5095, positions, s=28, color=PALETTE["orange"], label="mAP50–95", zorder=3, edgecolors="white", linewidths=0.6)
    ax.set_yticks(positions, labels=names, fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Average precision")
    ax.set_title(f"Per-class validation average precision · epoch {epoch}", loc="left", color=PALETTE["ink"], fontsize=11)
    polish_axis(ax, "x")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(destination, dpi=180, facecolor=PALETTE["surface"], bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="ckpts/indicdlp/selected_a6000_gpu16")
    parser.add_argument("--output", default="hf_model_release")
    parser.add_argument("--baseline-report", help="metrics.json from a zero-shot validation run on the same split")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    output = Path(args.output).resolve()
    csv_path = run_dir / "results.csv"
    weights = run_dir / "weights" / "best.pt"
    wandb_meta = json.loads((run_dir / "wandb_run.json").read_text(encoding="utf-8"))
    if not csv_path.is_file() or not weights.is_file():
        raise FileNotFoundError("Run directory must contain results.csv and weights/best.pt")
    fields, rows = normalized_csv(csv_path)
    if not rows:
        raise ValueError(f"No completed epochs in {csv_path}")
    records = epoch_records(run_dir)
    if len(records) != len(rows):
        raise ValueError(f"CSV has {len(rows)} epochs but {len(records)} callback reports")
    per_class = class_metrics(records)
    if not per_class:
        raise ValueError("No per-class validation metrics in callback reports")

    best_epoch, best_report = max(records, key=lambda item: float(item[1].get("val/fitness", float("-inf"))))
    last_epoch, last_report = records[-1]
    config_path = run_dir / "args.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    baseline = None
    if args.baseline_report:
        baseline = json.loads(Path(args.baseline_report).read_text(encoding="utf-8"))
        if baseline.get("split") != "val":
            raise ValueError("Baseline report must be from the validation split")
        if baseline.get("dataset") != config.get("data"):
            raise ValueError("Baseline report dataset path does not match this training run")
    assets = output / "assets"
    epoch_out = output / "epoch_metrics"
    assets.mkdir(parents=True, exist_ok=True)
    epoch_out.mkdir(parents=True, exist_ok=True)

    write_csv(output / "training_metrics.csv", fields, rows)
    per_class_fields = ["epoch", "class_id", "class", "targets", "precision", "recall", "f1", "map50", "map75", "map50_95"]
    write_csv(output / "per_class_validation.csv", per_class_fields, per_class)
    for epoch, data in records:
        (epoch_out / f"{epoch:04}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    plot_curves(rows, best_epoch, assets / "training_curves.png")
    plot_per_class(per_class, last_epoch, assets / f"per_class_map_epoch{last_epoch:02}.png")
    checkpoint_digest = hashlib.sha256()
    with weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    metric_keys = (
        "precision(B)", "recall(B)", "mAP50(B)", "mAP75(B)", "mAP50-95(B)", "macro_F1(B)"
    )

    def metrics(report: dict) -> dict:
        values = {}
        for name in metric_keys:
            key = f"val/metrics/{name}"
            if key in report:
                values[name] = report[key]
            elif name in ("precision(B)", "recall(B)", "mAP50(B)", "mAP50-95(B)"):
                values[name] = report.get(f"metrics/{name}")
        values["fitness"] = report.get("val/fitness")
        return values

    summary = {
        "run": {
            "wandb_id": wandb_meta.get("id"),
            "wandb_entity": wandb_meta.get("entity"),
            "wandb_project": wandb_meta.get("project"),
            "wandb_url": f"https://forge.coreweave.com/wandb/{wandb_meta.get('entity')}/{wandb_meta.get('project')}/runs/{wandb_meta.get('id')}" if all(wandb_meta.get(k) for k in ("entity", "project", "id")) else None,
        },
        "dataset": {
            "id": "ai4bharat/indicdlp",
            "revision": "7f23f6d8569dd6336534dd9700259b9843ecab5e",
            "selected_document_groups": ["acts-and-rules", "brochures", "forms", "newspapers", "manuals", "notices", "novels", "syllabi"],
            "test_metrics_in_export": False,
        },
        "training": {
            "architecture": "YOLOv10m DocLayout",
            "configured_epochs": config.get("epochs"),
            "logged_epochs": len(rows),
            "best_epoch_by_validation_fitness": best_epoch,
            "last_logged_epoch": last_epoch,
            "image_size": config.get("imgsz"),
            "batch_size": config.get("batch"),
            "optimizer": config.get("optimizer"),
            "initial_learning_rate": config.get("lr0"),
            "amp": config.get("amp"),
            "seed": config.get("seed"),
        },
        "validation": {
            "best_checkpoint": metrics(best_report),
            "last_logged_epoch": metrics(last_report),
            "pretrained_zero_shot_baseline": {
                "status": "evaluated" if baseline else "not_evaluated",
                "metrics": baseline.get("aggregate") if baseline else None,
            },
            "latest_epoch_target_boxes": int(sum(float(row["targets"]) for row in per_class if row["epoch"] == last_epoch)),
            "class_count": len({row["class_id"] for row in per_class}),
        },
        "checkpoint": {
            "filename": weights.name,
            "bytes": weights.stat().st_size,
            "sha256": checkpoint_digest.hexdigest(),
        },
        "notes": [
            "Metrics are validation results, not held-out test results.",
            "The local artifact export contains fewer epochs than the configured maximum; do not infer a test score from it.",
            "The checkpoint is kept outside the metrics export directory and is uploaded separately as best.pt.",
        ],
    }
    (output / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    card_path = output / "README.md"
    if baseline and card_path.is_file():
        aggregate = baseline.get("aggregate", {})
        values = [
            aggregate.get("metrics/precision(B)"),
            aggregate.get("metrics/recall(B)"),
            aggregate.get("metrics/mAP50(B)"),
            aggregate.get("metrics/mAP75(B)"),
            aggregate.get("metrics/mAP50-95(B)"),
            aggregate.get("metrics/macro_F1(B)"),
        ]
        formatted = [f"{value:.4f}" if isinstance(value, (int, float)) else "—" for value in values]
        lines = card_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.startswith("| Pretrained zero-shot baseline |"):
                lines[index] = "| Pretrained zero-shot baseline | — | " + " | ".join(formatted) + " |"
                break
        else:
            raise ValueError("Model card lacks the pretrained baseline table row")
        card_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "best_epoch": best_epoch, "last_epoch": last_epoch, "checkpoint_sha256": checkpoint_digest.hexdigest()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
