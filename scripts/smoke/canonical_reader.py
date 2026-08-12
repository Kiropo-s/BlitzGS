#!/usr/bin/env python3

import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scene.canonical_reader import DatasetContractError, read_canonical_scene
from scene.dataset_readers import CameraInfo, SceneInfo


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_scene(root: Path):
    split = root / "train"
    image = split / "images" / "frame.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 6), (10, 20, 30)).save(image)
    model = split / "sparse" / "0"
    model.mkdir(parents=True)
    (model / "cameras.txt").write_text(
        "1 PINHOLE 8 6 8 8 4 3\n", encoding="utf-8"
    )
    (model / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 frame.png\n\n", encoding="utf-8"
    )
    (model / "points3D.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n0 0 0 10 20 30\n",
        encoding="ascii",
    )
    _write_json(root / "dataset.json", {
        "schema_version": 1,
        "dataset": "Fixture",
        "scene": "scene",
        "camera_format": "colmap",
        "camera_convention": "opencv",
        "splits": {"train": "train"},
    })
    _write_json(root / "conversion_report.json", {
        "schema_version": 1,
        "validation": {"contract_valid": True, "rgb_ready": True},
    })
    _write_json(split / "frames.json", {
        "schema_version": 1,
        "split": "train",
        "frames": [{"frame_id": "stable_id", "image": "images/frame.png"}],
    })
    return root


def _read(root, split="train", eval_mode=False):
    return read_canonical_scene(root, split, eval_mode, CameraInfo, SceneInfo)


class CanonicalReaderTest(unittest.TestCase):
    def test_reads_contract_without_writing_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            before = sorted(path.relative_to(root) for path in root.rglob("*"))
            scene = _read(root)
            after = sorted(path.relative_to(root) for path in root.rglob("*"))
            self.assertEqual(before, after)
            self.assertEqual(len(scene.train_cameras), 1)
            self.assertEqual(scene.train_cameras[0].image_name, "stable_id")
            self.assertEqual(len(scene.point_cloud.points), 1)

    def test_undeclared_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            with self.assertRaisesRegex(DatasetContractError, "not declared"):
                _read(root, "val", True)

    def test_evaluation_uses_train_initializer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            manifest = json.loads((root / "dataset.json").read_text())
            manifest["splits"]["val"] = "train"
            _write_json(root / "dataset.json", manifest)
            frames = json.loads((root / "train/frames.json").read_text())
            frames["split"] = "val"
            _write_json(root / "train/frames.json", frames)
            scene = _read(root, "val", True)
            self.assertEqual(len(scene.point_cloud.points), 1)
            self.assertEqual(len(scene.test_cameras), 1)

    def test_unvalidated_scene_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            report = json.loads((root / "conversion_report.json").read_text())
            report["validation"]["rgb_ready"] = False
            _write_json(root / "conversion_report.json", report)
            with self.assertRaisesRegex(DatasetContractError, "not contract-valid and RGB-ready"):
                _read(root)

    def test_manifest_colmap_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            frames = json.loads((root / "train/frames.json").read_text())
            frames["frames"][0]["image"] = "images/other.png"
            _write_json(root / "train/frames.json", frames)
            Image.new("RGB", (8, 6)).save(root / "train/images/other.png")
            with self.assertRaisesRegex(DatasetContractError, "no matching COLMAP"):
                _read(root)

    def test_off_center_principal_point_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            (root / "train/sparse/0/cameras.txt").write_text(
                "1 PINHOLE 8 6 8 8 3 3\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(DatasetContractError, "off-center principal point"):
                _read(root)

    def test_non_train_split_cannot_optimize(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_scene(Path(temporary) / "scene")
            manifest = json.loads((root / "dataset.json").read_text())
            manifest["splits"]["val"] = "train"
            _write_json(root / "dataset.json", manifest)
            frames = json.loads((root / "train/frames.json").read_text())
            frames["split"] = "val"
            _write_json(root / "train/frames.json", frames)
            with self.assertRaisesRegex(DatasetContractError, "requires split='train'"):
                _read(root, "val", False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
