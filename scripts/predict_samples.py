#!/usr/bin/env python3
"""Run a trained DocLayout-YOLO checkpoint on a folder of sample images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicdlp.engine.training import load_model  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Trained best.pt checkpoint")
    parser.add_argument("--source", default="images", help="Image or directory")
    parser.add_argument("--output", default="runs/sample_detections")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--max-images", type=int, default=12)
    args = parser.parse_args()

    source = Path(args.source)
    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = sorted(
            p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
    else:
        parser.error(f"Source does not exist: {source}")
    if not images:
        parser.error(f"No supported images found under: {source}")
    if args.max_images < 1:
        parser.error("--max-images must be positive")
    images = images[: args.max_images]

    model = load_model(args.weights, args.device)
    results = model.predict(
        source=[str(p.resolve()) for p in images],
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        max_det=1000,
        save=True,
        project=str(Path(args.output).resolve().parent),
        name=Path(args.output).name,
        exist_ok=False,
        verbose=True,
    )
    output = Path(results[0].save_dir).resolve() if results else Path(args.output).resolve()
    print(f"Processed {len(images)} images; annotated images saved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
