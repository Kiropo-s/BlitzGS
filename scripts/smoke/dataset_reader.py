#!/usr/bin/env python3
"""Smoke tests for dataset loader selection and COLMAP camera splitting.

Run from any directory with the BlitzGS environment:

    python scripts/smoke/dataset_reader.py
    python scripts/smoke/dataset_reader.py -v

The tests use temporary files and stop Scene initialization immediately after
the dataset callback. They do not load a real dataset, initialize CUDA, or
start training.
"""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import scene as scene_module
from scene import Scene
from scene.dataset_readers import _split_colmap_cameras


class _CallbackReached(Exception):
    """Stop Scene initialization after recording the dataset callback."""


def _args(source_path, **overrides):
    values = {
        "source_path": str(source_path),
        "model_path": str(source_path),
        "images": "images",
        "eval": False,
        "dataset_type": "auto",
        "split_strategy": "auto",
        "llffhold": 8,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _capture_scene_callback(args, loader):
    captured = []

    def callback(*callback_args):
        captured.append(callback_args)
        raise _CallbackReached

    callbacks = dict(scene_module.sceneLoadTypeCallbacks)
    callbacks[loader] = callback
    with patch.object(scene_module, "sceneLoadTypeCallbacks", callbacks):
        with patch.object(scene_module.utils, "log_cpu_memory_usage"):
            with unittest.TestCase().assertRaises(_CallbackReached):
                Scene(args, gaussians=object())

    return captured[0]


class LoaderResolutionSmokeTest(unittest.TestCase):
    def test_explicit_dataset_types_are_case_insensitive(self):
        cases = {
            "colmap": "Colmap",
            "COLMAP": "Colmap",
            "city": "City",
            "CITY": "City",
        }
        for dataset_type, expected in cases.items():
            with self.subTest(dataset_type=dataset_type):
                args = _args("/unused", dataset_type=dataset_type)
                self.assertEqual(Scene._resolve_loader(args), expected)

    def test_missing_dataset_type_uses_auto_for_old_configs(self):
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, "sparse"))
            self.assertEqual(Scene._resolve_loader(_args(root)), "Colmap")

    def test_auto_detects_matrix_city_train_path(self):
        with tempfile.TemporaryDirectory(prefix="MatrixCity-") as root:
            source_path = os.path.join(root, "train")
            os.mkdir(source_path)
            self.assertEqual(Scene._resolve_loader(_args(source_path)), "City")

    def test_auto_detects_colmap_sparse_directory(self):
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, "sparse"))
            self.assertEqual(Scene._resolve_loader(_args(root)), "Colmap")

    def test_blender_layout_is_not_a_runtime_dataset_type(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "transforms_train.json").touch()
            with self.assertRaisesRegex(ValueError, "Cannot auto-detect"):
                Scene._resolve_loader(_args(root))

        with self.assertRaisesRegex(ValueError, "Unknown dataset_type"):
            Scene._resolve_loader(_args("/unused", dataset_type="blender"))

    def test_unknown_dataset_type_and_layout_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "Unknown dataset_type"):
            Scene._resolve_loader(_args("/unused", dataset_type="unknown"))

        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "Cannot auto-detect"):
                Scene._resolve_loader(_args(root))


class CallbackDispatchSmokeTest(unittest.TestCase):
    def test_colmap_uses_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, "sparse"))
            callback_args = _capture_scene_callback(_args(root), "Colmap")

        self.assertEqual(callback_args, (root, "images", False, 8, "all"))

    def test_city_auto_strategy_uses_the_complete_source_split(self):
        args = _args(
            "/unused",
            dataset_type="city",
            split_strategy="auto",
            llffhold=17,
        )
        callback_args = _capture_scene_callback(args, "City")
        self.assertEqual(
            callback_args,
            ("/unused", "images", False, 17, "all"),
        )

    def test_colmap_eval_auto_uses_all_cameras(self):
        args = _args(
            "/unused",
            dataset_type="colmap",
            eval=True,
        )
        callback_args = _capture_scene_callback(args, "Colmap")
        self.assertEqual(callback_args, ("/unused", "images", True, 8, "all"))


class ColmapSplitSmokeTest(unittest.TestCase):
    def test_all_strategy_uses_every_camera_for_training(self):
        cameras = [SimpleNamespace(image_path=f"/images/{index}.png") for index in range(3)]
        train, test = _split_colmap_cameras(cameras, False, 8, "all")
        self.assertEqual(train, cameras)
        self.assertEqual(test, [])

    def test_all_strategy_uses_every_camera_for_eval(self):
        cameras = [SimpleNamespace(image_path=f"/images/{index}.png") for index in range(3)]
        train, test = _split_colmap_cameras(cameras, True, 8, "all")
        self.assertEqual(train, cameras)
        self.assertEqual(test, cameras)

    def test_llffhold_strategy(self):
        cameras = [SimpleNamespace(image_path=f"/images/{index}.png") for index in range(5)]
        train, test = _split_colmap_cameras(cameras, False, 2, "llffhold")
        self.assertEqual(train, [cameras[1], cameras[3]])
        self.assertEqual(test, [cameras[0], cameras[2], cameras[4]])

    def test_invalid_split_settings_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "Unknown split_strategy"):
            _split_colmap_cameras([], False, 8, "unknown")
        with self.assertRaisesRegex(ValueError, "greater than one"):
            _split_colmap_cameras([], False, 1, "llffhold")


if __name__ == "__main__":
    unittest.main(verbosity=2)
