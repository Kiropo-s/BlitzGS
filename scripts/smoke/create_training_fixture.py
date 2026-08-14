#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from PIL import Image


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def create_fixture(root: Path):
    split = root / "train"
    images = split / "images"
    model = split / "sparse" / "0"
    images.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)

    frames = []
    image_lines = []
    colors = [(40, 80, 120), (60, 100, 140), (80, 120, 160), (100, 140, 180)]
    translations = [(-0.15, 0.0, 2.0), (0.15, 0.0, 2.0), (0.0, -0.15, 2.0), (0.0, 0.15, 2.0)]
    for index, (color, translation) in enumerate(zip(colors, translations), start=1):
        filename = f"frame_{index:02d}.png"
        Image.new("RGB", (32, 24), color).save(images / filename)
        frames.append({"frame_id": f"frame_{index:02d}", "image": f"images/{filename}"})
        tx, ty, tz = translation
        image_lines.extend(
            [f"{index} 1 0 0 0 {tx} {ty} {tz} 1 {filename}", ""]
        )

    (model / "cameras.txt").write_text(
        "1 PINHOLE 32 24 28 28 16 12\n", encoding="utf-8"
    )
    (model / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")

    vertices = []
    for y in range(8):
        for x in range(8):
            px = (x - 3.5) * 0.025
            py = (y - 3.5) * 0.025
            pz = 0.01 * ((x + y) % 3)
            vertices.append(f"{px} {py} {pz} {80 + x * 10} {80 + y * 10} 160")
    ply_header = (
        "ply\nformat ascii 1.0\nelement vertex 64\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    (model / "points3D.ply").write_text(
        ply_header + "\n".join(vertices) + "\n", encoding="ascii"
    )

    write_json(
        root / "dataset.json",
        {
            "schema_version": 1,
            "dataset": "BlitzGSFixture",
            "scene": "tiny",
            "camera_format": "colmap",
            "camera_convention": "opencv",
            "splits": {"train": "train"},
        },
    )
    write_json(
        root / "conversion_report.json",
        {
            "schema_version": 1,
            "validation": {"contract_valid": True, "rgb_ready": True},
        },
    )
    write_json(
        split / "frames.json",
        {"schema_version": 1, "split": "train", "frames": frames},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"output must be empty: {args.output}")
    create_fixture(args.output)
