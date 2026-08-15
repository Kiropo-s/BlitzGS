import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from utils.geometry_benchmark import (
    DepthPrior,
    decode_depth,
    depth_to_world_points,
    discover_depth_prior,
    metrics_from_distances,
    evaluate_point_clouds,
    fuse_tsdf,
    post_process_mesh,
    sample_mesh_surface,
    update_priority_sample,
)


class GeometryBenchmarkTests(unittest.TestCase):
    def test_mesh_sampling_count_is_independent_of_tessellation(self):
        coarse = SimpleNamespace(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
            triangles=np.array([[0, 1, 2], [0, 2, 3]]),
        )
        fine = SimpleNamespace(
            vertices=np.array([
                [0, 0, 0], [0.5, 0, 0], [1, 0, 0],
                [0, 0.5, 0], [0.5, 0.5, 0], [1, 0.5, 0],
                [0, 1, 0], [0.5, 1, 0], [1, 1, 0],
            ]),
            triangles=np.array([
                [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
                [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7],
            ]),
        )

        coarse_points = sample_mesh_surface(coarse, 0.1, 4.0, seed=42)
        fine_points = sample_mesh_surface(fine, 0.1, 4.0, seed=42)

        self.assertEqual(len(coarse_points), 400)
        self.assertEqual(len(fine_points), 400)

    def test_mesh_sampling_honors_protocol_cap_and_is_deterministic(self):
        mesh = SimpleNamespace(
            vertices=np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]]),
            triangles=np.array([[0, 1, 2]]),
        )
        first = sample_mesh_surface(mesh, 0.1, 4.0, max_points=37, seed=7, chunk_size=11)
        second = sample_mesh_surface(mesh, 0.1, 4.0, max_points=37, seed=7, chunk_size=11)

        self.assertEqual(len(first), 37)
        np.testing.assert_array_equal(first, second)

    def test_precision_recall_f1_at_multiple_thresholds(self):
        result = metrics_from_distances(
            pred_to_gt=[0.01, 0.10, 0.30, 2.0],
            gt_to_pred=[0.02, 0.15, 0.40, 0.60],
            thresholds=[0.1, 0.5],
        )
        self.assertEqual(result["0.1"]["precision"], 0.25)
        self.assertEqual(result["0.1"]["recall"], 0.25)
        self.assertEqual(result["0.1"]["f1"], 0.25)
        self.assertEqual(result["0.5"]["precision"], 0.75)
        self.assertEqual(result["0.5"]["recall"], 0.75)

    def test_z_depth_backprojection_and_pose(self):
        depth = np.array([[2.0, 2.0], [0.0, 2.0]], dtype=np.float32)
        intrinsic = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 1]])
        world_to_camera = np.eye(4)
        world_to_camera[0, 3] = -10.0
        points = depth_to_world_points(depth, intrinsic, world_to_camera)
        expected = np.array([[10, 0, 2], [11, 0, 2], [11, 1, 2]], dtype=np.float32)
        np.testing.assert_allclose(points, expected)

    def test_depth_metadata_scale_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "depth.png"
            cv2.imwrite(str(path), np.array([[10, 0], [20, 30]], dtype=np.uint16))
            prior = DepthPrior(
                root=Path(temporary), metadata_path=Path(temporary) / "metadata.json",
                directory=Path(temporary), extension=".png", scale=0.1,
                shift=-0.5, invalid="non_finite_or_non_positive",
            )
            np.testing.assert_allclose(
                decode_depth(path, prior), np.array([[0.5, 0], [1.5, 2.5]], dtype=np.float32)
            )

    def test_rgba_depth_ignores_alpha_channel(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "depth.png"
            scalar = np.array([[10, 20], [30, 40]], dtype=np.uint16)
            rgba = np.dstack((scalar, scalar, scalar, np.ones_like(scalar)))
            cv2.imwrite(str(path), rgba)
            prior = DepthPrior(
                root=Path(temporary), metadata_path=Path(temporary) / "metadata.json",
                directory=Path(temporary), extension=".png", scale=1.0,
                shift=0.0, invalid="non_finite_or_non_positive",
            )
            np.testing.assert_array_equal(decode_depth(path, prior), scalar.astype(np.float32))

    def test_prior_discovery_requires_unique_geometry_ready_prior(self):
        with tempfile.TemporaryDirectory() as temporary:
            priors = Path(temporary) / "test" / "priors"
            for name in ("a", "b"):
                root = priors / name
                (root / "depth").mkdir(parents=True)
                (root / "metadata.json").write_text(json.dumps({
                    "depth": {
                        "readiness": "geometry_ready", "representation": "z_depth",
                        "directory": "depth", "extension": ".exr",
                    }
                }))
            with self.assertRaisesRegex(ValueError, "multiple candidates"):
                discover_depth_prior(temporary)
            self.assertEqual(discover_depth_prior(temporary, prior_name="a").root.name, "a")

    def test_streaming_priority_sample_is_bounded_and_deterministic(self):
        chunks = [np.arange(i, i + 30, dtype=np.float32).reshape(-1, 3) for i in (0, 30)]
        outputs = []
        for _ in range(2):
            rng = np.random.default_rng(42)
            points = priorities = None
            for chunk in chunks:
                points, priorities = update_priority_sample(points, priorities, chunk, 7, rng)
            outputs.append(points)
        self.assertEqual(len(outputs[0]), 7)
        np.testing.assert_array_equal(outputs[0], outputs[1])

    def test_synthetic_tsdf_to_geometry_metrics(self):
        height = width = 64
        depth = np.full((height, width), 2.0, dtype=np.float32)
        alpha = np.ones_like(depth)
        intrinsic = np.array([
            [60.0, 0.0, 31.5], [0.0, 60.0, 31.5], [0.0, 0.0, 1.0]
        ])
        extrinsic = np.eye(4)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache_path = root / "depth.npz"
            np.savez(cache_path, depth=depth, alpha=alpha)
            mesh = fuse_tsdf([{
                "path": str(cache_path),
                "intrinsic": intrinsic.tolist(),
                "world_to_camera": extrinsic.tolist(),
            }], root / "fuse.ply", voxel_size=0.04, sdf_trunc=0.12,
                depth_trunc=3.0, alpha_threshold=0.5)
            mesh = post_process_mesh(mesh, clusters_to_keep=10, min_triangles=10)
            prediction = sample_mesh_surface(
                mesh, voxel_size=0.02, samples_per_voxel=4.0,
                max_points=20_000, seed=42,
            )
            reference = depth_to_world_points(depth, intrinsic, extrinsic)
            result = evaluate_point_clouds(
                prediction, reference, [0.05, 0.1], 0.02,
                alignment="none", max_points=20_000, seed=42,
            )
        self.assertGreater(len(mesh.vertices), 0)
        self.assertGreater(result["metrics"]["0.05"]["f1"], 0.98)
        self.assertEqual(result["metrics"]["0.1"]["f1"], 1.0)

    def test_icp_alignment_reuses_one_rigid_transform(self):
        rng = np.random.default_rng(42)
        reference = rng.uniform(-2.0, 2.0, size=(2000, 3))
        shift = np.array([0.01, -0.005, 0.003])
        result = evaluate_point_clouds(
            reference + shift, reference, [0.02, 0.05], 0.005,
            alignment="icp", max_points=10_000, seed=42,
        )
        transform = np.asarray(result["alignment_transform"])
        np.testing.assert_allclose(transform[:3, 3], -shift, atol=1e-10)
        self.assertEqual(result["metrics"]["0.02"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
