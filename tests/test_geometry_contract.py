import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from geometry_benchmark import (
    CACHE_VERSION,
    _apply_protocol,
    _camera_fingerprint,
    _close_process_group,
    _comparability_reasons,
    _full_gaussian_inputs,
    _rank_zero_value,
)
from utils.geometry_contract import (
    GeometryContractError,
    checkpoint_fingerprint,
    contract_fingerprint,
    discover_geometry_reference,
    file_sha256,
)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_depth_scene(root):
    _write(root / "dataset.json", {
        "schema_version": 2,
        "dataset": "MatrixCity",
        "scene": "small_city_aerial",
        "camera_format": "colmap",
        "camera_convention": "opencv",
        "coordinates": {"name": "canonical_scene", "unit": "scene_unit"},
        "splits": {"train": "train", "test": "test"},
        "geometry_references": {
            "matrixcity_gt_depth": "geometry/references/matrixcity_gt_depth/metadata.json"
        },
    })
    _write(root / "conversion_report.json", {
        "schema_version": 2,
        "validation": {"contract_valid": True, "rgb_ready": True},
    })
    _write(root / "geometry/references/matrixcity_gt_depth/metadata.json", {
        "schema_version": 2,
        "reference_id": "matrixcity_gt_depth",
        "type": "depth_sequence",
        "readiness": "geometry_ready",
        "coordinate_system": "canonical_scene",
        "unit": "scene_unit",
        "source": {"split": "test", "prior_id": "matrixcity_gt", "modality": "depth"},
        "provenance": {},
    })
    _write(root / "test/priors/matrixcity_gt/metadata.json", {
        "schema_version": 2,
        "producer": {"name": "matrixcity_gt"},
        "readiness": "partial",
        "depth": {
            "directory": "depth", "extension": ".exr", "readiness": "geometry_ready",
            "decoder": "openexr", "layout": "HW", "representation": "z_depth",
            "unit": "scene_unit", "scale": 0.0001, "shift": 0.0,
            "invalid": "non_finite_or_non_positive",
            "valid_range": {"min": 0.0, "max": 6.5},
            "resolution_relation": "pixel_aligned_with_rgb",
        },
    })
    depth_root = root / "test/priors/matrixcity_gt/depth"
    depth_root.mkdir()
    (depth_root / "frame.exr").write_bytes(b"depth v1")
    _write(root / "test/frames.json", {
        "schema_version": 2,
        "split": "test",
        "frames": [{"frame_id": "frame", "image": "images/frame.png"}],
    })
    return root


class GeometryContractTests(unittest.TestCase):
    def test_prediction_render_uses_complete_checkpoint_without_lod(self):
        gaussians = SimpleNamespace(
            get_xyz="xyz", get_scaling="scales", get_rotation="rotations",
            get_features="features", get_opacity="opacity",
            get_lod_indices=unittest.mock.Mock(side_effect=AssertionError("LOD used")),
        )

        self.assertEqual(
            _full_gaussian_inputs(gaussians),
            ("xyz", "scales", "rotations", "features", "opacity"),
        )
        gaussians.get_lod_indices.assert_not_called()

    def test_protocol_controls_prediction_render_resolution(self):
        args = SimpleNamespace()
        protocol = {
            "thresholds": [0.1], "alignment": "none",
            "tsdf_voxel_size": 0.05, "sdf_trunc": 0.2,
            "alpha_threshold": 0.5, "mesh_clusters": 1000,
            "max_points": 100, "seed": 42, "eval_voxel_size": 0.05,
            "render_resolution": 4,
            "surface_samples_per_voxel": 4.0,
        }

        _apply_protocol(args, protocol)

        self.assertEqual(args.resolution, 4)
        self.assertEqual(args.surface_samples_per_voxel, 4.0)
        self.assertGreaterEqual(CACHE_VERSION, 5)

    def test_rank_zero_error_is_broadcast_before_raising(self):
        context = SimpleNamespace(
            distributed=SimpleNamespace(global_rank=0), device="cuda:0"
        )
        error = OSError("reference depth is unreadable")

        with unittest.mock.patch(
            "geometry_benchmark.dist.is_initialized", return_value=True
        ), unittest.mock.patch(
            "geometry_benchmark.dist.broadcast_object_list"
        ) as broadcast:
            with self.assertRaisesRegex(
                RuntimeError,
                "Dataset fingerprint failed on rank 0: OSError: reference depth is unreadable",
            ):
                _rank_zero_value(
                    context,
                    "Dataset fingerprint",
                    unittest.mock.Mock(side_effect=error),
                )

        broadcast.assert_called_once()
        payload = broadcast.call_args.args[0]
        self.assertEqual(payload, [None, "OSError: reference depth is unreadable"])

    def test_nonzero_rank_raises_broadcast_rank_zero_error(self):
        context = SimpleNamespace(
            distributed=SimpleNamespace(global_rank=1), device="cuda:1"
        )
        compute = unittest.mock.Mock()

        def receive_error(payload, **_kwargs):
            payload[1] = "FileNotFoundError: missing.exr"

        with unittest.mock.patch(
            "geometry_benchmark.dist.is_initialized", return_value=True
        ), unittest.mock.patch(
            "geometry_benchmark.dist.broadcast_object_list",
            side_effect=receive_error,
        ):
            with self.assertRaisesRegex(RuntimeError, "missing.exr"):
                _rank_zero_value(context, "Dataset fingerprint", compute)

        compute.assert_not_called()

    def test_process_group_cleanup_has_no_trailing_barrier(self):
        with unittest.mock.patch(
            "geometry_benchmark.dist.is_initialized", return_value=True
        ), unittest.mock.patch(
            "geometry_benchmark.dist.destroy_process_group"
        ) as destroy, unittest.mock.patch(
            "geometry_benchmark.dist.barrier"
        ) as barrier:
            _close_process_group()

        destroy.assert_called_once_with()
        barrier.assert_not_called()

    def test_checkpoint_fingerprint_includes_optional_octree_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_dir = Path(temporary) / "iteration_100"
            checkpoint_dir.mkdir()
            ply_path = checkpoint_dir / "point_cloud.ply"
            ply_path.write_bytes(b"ply checkpoint")

            without_octree = checkpoint_fingerprint(ply_path)
            octree_path = checkpoint_dir / "octree_state.pt"
            octree_path.write_bytes(b"octree state v1")
            with_octree = checkpoint_fingerprint(ply_path)
            self.assertNotEqual(without_octree, with_octree)

            octree_path.write_bytes(b"octree state v2")
            self.assertNotEqual(with_octree, checkpoint_fingerprint(ply_path))

    def test_protocol_change_invalidates_camera_cache_key(self):
        record = {
            "frame_id": "frame", "intrinsic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "world_to_camera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        }
        first = _camera_fingerprint(record, "dataset", "checkpoint", "protocol-a")
        second = _camera_fingerprint(record, "dataset", "checkpoint", "protocol-b")
        self.assertNotEqual(first, second)

    def test_limited_view_runs_are_not_comparable(self):
        reasons = _comparability_reasons(SimpleNamespace(
            allow_unsafe_reference_overrides=False,
            reference_view_limit=8,
            num_train_cameras=8,
        ))
        self.assertEqual(len(reasons), 2)

    def test_loads_v2_depth_reference_with_canonical_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_depth_scene(Path(temporary))
            reference, manifest = discover_geometry_reference(root)
            self.assertEqual(reference.reference_id, "matrixcity_gt_depth")
            self.assertEqual(reference.scale, 0.0001)
            self.assertEqual(reference.valid_max, 6.5)
            self.assertEqual(len(contract_fingerprint(root, reference, manifest)), 64)

    def test_depth_file_change_invalidates_contract_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_depth_scene(Path(temporary))
            reference, manifest = discover_geometry_reference(root)
            first = contract_fingerprint(root, reference, manifest)
            (reference.directory / "frame.exr").write_bytes(b"depth v2")
            second = contract_fingerprint(root, reference, manifest)
            self.assertNotEqual(first, second)

    def test_geometry_rejects_v1_scene(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = _make_depth_scene(Path(temporary))
            manifest = json.loads((root / "dataset.json").read_text())
            manifest["schema_version"] = 1
            _write(root / "dataset.json", manifest)
            with self.assertRaisesRegex(GeometryContractError, "contract-v2"):
                discover_geometry_reference(root)

    def test_point_cloud_asset_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            asset = root / "geometry/references/gt/reference.ply"
            asset.parent.mkdir(parents=True)
            asset.write_text(
                "ply\nformat ascii 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\n"
                "end_header\n0 0 0\n", encoding="ascii",
            )
            _write(root / "dataset.json", {
                "schema_version": 2, "dataset": "Fixture", "scene": "scene",
                "coordinates": {"name": "canonical_scene", "unit": "scene_unit"},
                "splits": {"train": "train"},
                "geometry_references": {"gt": "geometry/references/gt/metadata.json"},
            })
            _write(root / "conversion_report.json", {
                "schema_version": 2, "validation": {"contract_valid": True}
            })
            _write(asset.parent / "metadata.json", {
                "schema_version": 2, "reference_id": "gt", "type": "point_cloud",
                "readiness": "geometry_ready", "coordinate_system": "canonical_scene",
                "unit": "scene_unit", "asset": {
                    "path": "reference.ply", "format": "ply", "sha256": file_sha256(asset),
                }, "provenance": {},
            })
            reference, _ = discover_geometry_reference(root)
            self.assertEqual(reference.reference_type, "point_cloud")
            asset.write_text(asset.read_text() + "1 1 1\n", encoding="ascii")
            with self.assertRaisesRegex(GeometryContractError, "hash mismatch"):
                discover_geometry_reference(root)


if __name__ == "__main__":
    unittest.main()
