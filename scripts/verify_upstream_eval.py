#!/usr/bin/env python3
"""Verify files required by the four LoRASculpt upstream evaluators."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
if __package__:
    from .prepare_upstream_eval import FINAL_OCR_SHA256, ocr_eval_paths
else:
    from prepare_upstream_eval import FINAL_OCR_SHA256, ocr_eval_paths


def load_lines(path: Path):
    """Read one question record per nonempty JSONL line."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_jsonl(path: Path, image_root: Path) -> int:
    """Check every question's image and return the split size."""
    rows = load_lines(path)
    missing = [row["image"] for row in rows if not (image_root / row["image"]).is_file()]
    if missing:
        raise RuntimeError(f"{path}: missing {len(missing)} images, first={missing[0]}")
    print(f"OK {path}: rows={len(rows)} images={len({row['image'] for row in rows})}")
    return len(rows)


def main() -> None:
    """Check shared assets and enforce dataset sizes for the final protocol."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.eval_root
    ocr_questions, ocr_images = ocr_eval_paths(root)
    inputs = [
        ("gqa", root / "gqa/llava_gqa_testdev_balanced.jsonl", root / "gqa/data/images"),
        ("textvqa", root / "textvqa/llava_textvqa_val_v051_ocr.jsonl", root / "textvqa/train_images"),
        ("okvqa", root / "okvqa/okvqa_val.jsonl", root / "okvqa/val2014"),
        ("ocrvqa", ocr_questions, ocr_images),
    ]
    final_protocol = os.environ.get("LORASCULPT_FINAL_OCR") == "1"
    if final_protocol:
        config_path = Path(__file__).resolve().parents[1] / "configs/paper_eval_provenance.json"
        benchmarks = json.loads(config_path.read_text(encoding="utf-8"))
    for dataset, questions, images in inputs:
        count = check_jsonl(questions, images)
        if final_protocol and count != benchmarks[dataset]["count"]:
            raise ValueError(f"{questions}: expected {benchmarks[dataset]['count']} rows, got {count}")
    if final_protocol and hashlib.sha256(ocr_questions.read_bytes()).hexdigest() != FINAL_OCR_SHA256:
        raise ValueError(f"Final OCR-VQA annotation checksum mismatch: {ocr_questions}")
    for path in [
        root / "okvqa/mscoco_val2014_annotations.json",
        root / "okvqa/OpenEnded_mscoco_val2014_questions.json",
        root / "textvqa/TextVQA_0.5.1_val.json",
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"OK {path}")


if __name__ == "__main__":
    main()
