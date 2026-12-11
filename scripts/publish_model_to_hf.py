#!/usr/bin/env python3
"""Publish the model card, logged metrics, charts, and best checkpoint to HF."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicdlp.environment import load_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repo, e.g. user/indicdlp-doclayout-yolo")
    parser.add_argument("--checkpoint", default="ckpts/indicdlp/selected_a6000_gpu16/weights/best.pt")
    parser.add_argument("--release-dir", default="hf_model_release")
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--public", action="store_true", help="Create/publish a public model repo")
    visibility.add_argument("--private", action="store_true", help="Create/publish a private model repo (default)")
    args = parser.parse_args()

    load_environment()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN")
    if not token:
        parser.error("Set HF_TOKEN or HF_HUB_TOKEN in the environment or repository .env")

    checkpoint = Path(args.checkpoint).resolve()
    release_dir = Path(args.release_dir).resolve()
    readme = release_dir / "README.md"
    summary = release_dir / "metrics_summary.json"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if not readme.is_file() or not summary.is_file():
        parser.error(f"Release directory is incomplete: {release_dir}")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    identity = api.whoami()
    private = not args.public
    repo_url = api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(release_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Add IndicDLP DocLayout-YOLO model card and metrics",
    )
    api.upload_file(
        path_or_fileobj=str(checkpoint),
        path_in_repo="best.pt",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload best validation checkpoint",
    )
    print(f"Published as {repo_url} (owner: {identity.get('name', 'authenticated user')})")
    print(f"Checkpoint: best.pt ({checkpoint.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
