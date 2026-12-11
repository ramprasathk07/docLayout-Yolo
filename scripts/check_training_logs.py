"""Find actual epoch logs and W&B run links without touching a running trainer."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
from urllib.parse import quote


def metric_values(values):
    result = {}
    for key, value in values.items():
        key = key.strip()
        if not key.startswith(("train/", "val/", "metrics/", "lr/")):
            continue
        try:
            number = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(number):
            result[key] = number
    return result


def inspect_run(folder, ui_base="https://forge.coreweave.com/wandb"):
    result = {"directory": str(folder), "completed_csv_epochs": 0}
    files = []
    csv_path = folder / "results.csv"
    if csv_path.exists():
        files.append(csv_path)
        text = csv_path.read_text(encoding="utf-8")
        # A live trainer may be appending its final row; inspect complete lines.
        complete = "".join(
            line for line in text.splitlines(keepends=True) if line.endswith("\n")
        )
        rows = list(csv.DictReader(io.StringIO(complete)))
        result["completed_csv_epochs"] = len(rows)
        if rows:
            last = {key.strip(): value for key, value in rows[-1].items() if key}
            result["last_csv_epoch"] = last.get("epoch")
            result["csv_metrics"] = metric_values(last)
    epochs = sorted((folder / "reports/epochs").glob("*.json"))
    result["epoch_report_count"] = len(epochs)
    if epochs:
        files.append(epochs[-1])
        report = json.loads(epochs[-1].read_text(encoding="utf-8"))
        result["latest_epoch_report"] = str(epochs[-1])
        result["reported_epoch"] = report.get("epoch")
        result["reported_metrics"] = metric_values(report)
        result["callback_status"] = (
            "Epoch callback wrote local metrics; check the linked W&B run for ingestion/panels."
        )
    elif result["completed_csv_epochs"]:
        result["callback_status"] = (
            "Trainer saved epoch CSV rows, but custom epoch callback reports are missing."
        )
    else:
        result["callback_status"] = (
            "No completed epoch recorded here; this may be a startup attempt or an unfinished first epoch."
        )
    metadata = folder / "wandb_run.json"
    if metadata.exists():
        files.append(metadata)
        run = json.loads(metadata.read_text(encoding="utf-8"))
        result["wandb_mode"] = run.get("mode")
        result["wandb_run_id"] = run.get("id")
        if all(run.get(key) for key in ("entity", "project", "id")):
            route = "/".join(
                quote(str(run[key]), safe="") for key in ("entity", "project")
            )
            result["wandb_run_url"] = (
                f"{ui_base.rstrip('/')}/{route}/runs/{quote(str(run['id']), safe='')}"
            )
    result["last_log_mtime"] = max((path.stat().st_mtime for path in files), default=0)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/indicdlp"))
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--wandb-ui-base", default="https://forge.coreweave.com/wandb")
    args = parser.parse_args(argv)
    if args.limit < 1 or not args.root.is_dir():
        parser.error("Use an existing --root directory and positive --limit")
    records = []
    for folder in args.root.iterdir():
        if folder.is_dir() and any(
            (folder / name).exists() for name in ("results.csv", "wandb_run.json")
        ):
            records.append(inspect_run(folder, args.wandb_ui_base))
    records.sort(key=lambda record: record["last_log_mtime"], reverse=True)
    print(json.dumps(records[: args.limit], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
