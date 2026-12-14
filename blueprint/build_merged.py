"""Merge normalized DeepCAD, Fusion360 and CAD-Recode rows for supervised training."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepcad-json", type=Path, required=True)
    parser.add_argument("--fusion-json", type=Path, required=True)
    parser.add_argument("--recode-json", type=Path, required=True)
    parser.add_argument("--deepcad-images", type=Path, required=True)
    parser.add_argument("--fusion-images", type=Path, required=True)
    parser.add_argument("--recode-images", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    args = parser.parse_args()

    image_root = args.image_root.resolve()
    image_root.mkdir(parents=True, exist_ok=True)
    sources = {
        "deepcad": args.deepcad_images.resolve(),
        "fusion": args.fusion_images.resolve(),
        "recode": args.recode_images.resolve(),
    }
    for name, target in sources.items():
        if not target.is_dir():
            raise FileNotFoundError(target)
        link = image_root / name
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise ValueError(f"{link} points to {link.resolve()}, expected {target}")
        elif link.exists():
            raise FileExistsError(f"{link} exists and is not a symlink")
        else:
            link.symlink_to(Path(os.path.relpath(target, link.parent)), target_is_directory=True)

    rows: list[dict] = []
    for row in json.loads(args.deepcad_json.read_text(encoding="utf-8")):
        conv = ast.literal_eval(row["conversations"]) if isinstance(row["conversations"], str) else row["conversations"]
        rows.append({"id": f"deepcad_{row['id']}", "image": "deepcad/" + row["image"], "conversations": conv})
    for converted in (args.fusion_json, args.recode_json):
        converted_rows = json.loads(converted.read_text(encoding="utf-8"))
        rows.extend(converted_rows)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
