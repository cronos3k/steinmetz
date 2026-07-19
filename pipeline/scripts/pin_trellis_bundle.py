#!/usr/bin/env python3
"""Download a reproducible original-TRELLIS variant bundle into a local directory.

Run this inside the isolated TRELLIS environment, for example:

    python scripts/pin_trellis_bundle.py --target-dir /home/gregor/models/trellis-variant-large

It pins the text model, its decoder bundle, and its CLIP dependency by immutable Hugging
Face revision, then rewrites a *local copy* of pipeline.json to reference only local paths.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download


TEXT_REPO = "microsoft/TRELLIS-text-large"
TEXT_REVISION = "4aad9f4a110329a410974d7f41ce5333a9a1fc87"
DECODER_REPO = "JeffreyXiang/TRELLIS-image-large"
DECODER_REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def _download(repo_id: str, revision: str, destination: Path) -> str:
    return snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=destination,
        local_dir_use_symlinks=False,
    )


def _file_metadata(repo_id: str, revision: str) -> list[dict[str, Any]]:
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    files: list[dict[str, Any]] = []
    for sibling in info.siblings:
        lfs = sibling.lfs or {}
        files.append(
            {
                "path": sibling.rfilename,
                "size_bytes": sibling.size,
                "sha256": lfs.get("sha256"),
            }
        )
    return files


def _rewrite_pipeline(text_dir: Path, decoder_dir: Path, clip_dir: Path) -> Path:
    original = text_dir / "pipeline.json"
    original_copy = text_dir / "pipeline.upstream.json"
    original_copy.write_bytes(original.read_bytes())
    pipeline = json.loads(original.read_text(encoding="utf-8"))
    models = pipeline["args"]["models"]
    prefix = f"{DECODER_REPO}/"
    for model_name, model_path in list(models.items()):
        if isinstance(model_path, str) and model_path.startswith(prefix):
            models[model_name] = str(decoder_dir / model_path.removeprefix(prefix))
    pipeline["args"]["text_cond_model"] = str(clip_dir)
    original.write_text(json.dumps(pipeline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return original


def main() -> None:
    parser = argparse.ArgumentParser(description="Pin a local original-TRELLIS text-large bundle.")
    parser.add_argument("--target-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    target = arguments.target_dir.expanduser().resolve()
    text_dir = target / "text-large"
    decoder_dir = target / "image-large-decoders"
    clip_dir = target / "clip-vit-large-patch14"

    manifest = {
        "bundle_api": "trellis-local-bundle/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "components": [
            {"repository": TEXT_REPO, "revision": TEXT_REVISION, "destination": str(text_dir)},
            {"repository": DECODER_REPO, "revision": DECODER_REVISION, "destination": str(decoder_dir)},
            {"repository": CLIP_REPO, "revision": CLIP_REVISION, "destination": str(clip_dir)},
        ],
    }
    if arguments.dry_run:
        print(json.dumps(manifest, indent=2))
        return

    target.mkdir(parents=True, exist_ok=True)
    for component, destination in zip(manifest["components"], (text_dir, decoder_dir, clip_dir), strict=True):
        _download(component["repository"], component["revision"], destination)
        component["files"] = _file_metadata(component["repository"], component["revision"])
    local_pipeline = _rewrite_pipeline(text_dir, decoder_dir, clip_dir)
    manifest["entrypoint"] = str(text_dir)
    manifest["rewritten_pipeline"] = str(local_pipeline)
    (target / "bundle-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(local_pipeline)


if __name__ == "__main__":
    main()
