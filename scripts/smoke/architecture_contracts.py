#!/usr/bin/env python3

import io
from argparse import ArgumentParser, Namespace
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from arguments import DistributionParams, ModelParams, OptimizationParams
from gaussian_renderer.contracts import RenderCameraResult, RenderResult
from gaussian_renderer.pipeline import DISTRIBUTED_RENDERERS, SINGLE_VIEW_RENDERERS
from gaussian_renderer.workload.strategies import (
    WORKLOAD_SCHEDULERS,
    WORKLOAD_STRATEGIES,
)
from scene.algorithm_registry import CULLING_ALGORITHMS
from scene.culling import IMPORTANCE_METRICS
from scene.distribution import GRADIENT_SYNC_ALGORITHMS, REDISTRIBUTION_ALGORITHMS
from scene.sampling import SceneDataset
from training.reporting import log_flattening_diagnostics
from training.losses import SINGLE_VIEW_NORMAL_STRATEGIES
from utils.config_io import load_config, parse_config, write_config
from utils.registry import AlgorithmRegistry
from utils.runtime_context import RuntimeContext


class _Scalar:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def item(self):
        return self.value


class _Camera:
    def __init__(self, uid):
        self.uid = uid
        self.original_image_backup = object()
        self.nearest_id = []


class ArchitectureContractTest(unittest.TestCase):
    def test_historical_algorithms_are_registered(self):
        self.assertEqual(
            set(WORKLOAD_STRATEGIES.names()),
            {"uniform", "dynamic_adjustment", "grid", "final"},
        )
        self.assertEqual(set(WORKLOAD_SCHEDULERS.names()), {"adaptive_history", "final"})
        self.assertEqual(
            set(SINGLE_VIEW_RENDERERS.names()),
            {"standard", "importance", "simplified"},
        )
        self.assertEqual(set(DISTRIBUTED_RENDERERS.names()), {"distributed_final"})
        self.assertEqual(
            set(GRADIENT_SYNC_ALGORITHMS.names()),
            {"dense", "sparse", "fused_dense", "fused_sparse"},
        )
        self.assertEqual(
            set(REDISTRIBUTION_ALGORITHMS.names()),
            {"no_redistribute", "random_redistribute"},
        )
        self.assertEqual(
            set(CULLING_ALGORITHMS.names()),
            {"intersection_sampling", "intersection_preserving"},
        )
        self.assertEqual(set(IMPORTANCE_METRICS.names()), {"indoor", "outdoor"})
        for registry in (
            WORKLOAD_STRATEGIES, WORKLOAD_SCHEDULERS, SINGLE_VIEW_RENDERERS,
            DISTRIBUTED_RENDERERS, GRADIENT_SYNC_ALGORITHMS,
            REDISTRIBUTION_ALGORITHMS, CULLING_ALGORITHMS, IMPORTANCE_METRICS,
        ):
            for name in registry.names():
                self.assertTrue(callable(registry.get(name)))

    def test_registry_rejects_duplicates_and_unknown_names(self):
        registry = AlgorithmRegistry("test")
        registry.register("one", object())
        with self.assertRaisesRegex(ValueError, "Duplicate test algorithm"):
            registry.register("one", object())
        with self.assertRaisesRegex(ValueError, "choose from: one"):
            registry.get("missing")

    def test_runtime_context_is_explicit_and_owns_layout(self):
        first = RuntimeContext(args=Namespace(local_sampling=False))
        second = RuntimeContext()
        first.iteration = 17
        first.image_layout.height = 480
        first.image_layout.width = 640
        self.assertIsNone(second.iteration)
        self.assertEqual(first.image_layout.num_pixels, 480 * 640)
        self.assertEqual((first.image_layout.tile_y, first.image_layout.tile_x), (30, 40))

    def test_renderer_contracts_are_native_fields(self):
        camera = RenderCameraResult(radii=object())
        rendered = RenderResult([], [], [], [], [], [camera], [])
        self.assertIs(rendered.cameras[0], camera)
        self.assertFalse(hasattr(rendered, "as_legacy"))

    def test_single_config_format_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = Namespace(path="a b", enabled=True, values=[1, 2], count=3)
            write_config(root, expected)
            self.assertEqual(vars(load_config(root)), vars(expected))
            self.assertTrue((root / "cfg_args").is_file())
            self.assertFalse((root / "cfg_args.json").exists())

    def test_config_parser_rejects_code_execution(self):
        with self.assertRaises((ValueError, TypeError)):
            parse_config("__import__('os').system('false')")
        with self.assertRaises((ValueError, TypeError)):
            parse_config("Namespace(value=open('/tmp/x', 'w'))")

    def test_no_deleted_compatibility_imports(self):
        forbidden = (
            "train_internal", "gaussian_renderer.workload_division",
            "gaussian_renderer.workload.final", "from scene import Scene",
            "from gaussian_renderer import",
        )
        for path in PROJECT_ROOT.rglob("*.py"):
            if "submodule" in path.parts or path == Path(__file__):
                continue
            source = path.read_text(encoding="utf-8")
            for value in forbidden:
                self.assertNotIn(value, source, f"{value!r} in {path}")

    def test_critical_defaults_remain_stable(self):
        parser = ArgumentParser()
        model = ModelParams(parser)
        optimization = OptimizationParams(parser)
        distribution = DistributionParams(parser)
        self.assertEqual(model.split, "train")
        self.assertEqual(model.sh_degree, 3)
        self.assertEqual(optimization.iterations, 100_000)
        self.assertEqual(optimization.scale_loss_weight, 30.0)
        self.assertEqual(optimization.scale_loss_from_iter, 7000)
        self.assertEqual(optimization.single_view_weight, 0.0)
        self.assertEqual(optimization.single_view_weight_from_iter, 7000)
        self.assertEqual(
            optimization.single_view_normal_strategy, "global_depth"
        )
        self.assertTrue(optimization.use_octree_lod)
        self.assertEqual(distribution.bsz, 1)
        self.assertTrue(distribution.gaussians_distribution)

    def test_single_view_normal_strategies_are_registered(self):
        self.assertEqual(
            set(SINGLE_VIEW_NORMAL_STRATEGIES.names()),
            {"global_depth", "local_depth"},
        )
        with self.assertRaisesRegex(ValueError, "choose from: global_depth, local_depth"):
            SINGLE_VIEW_NORMAL_STRATEGIES.get("missing")

    def test_flattening_log_format_is_stable(self):
        output = io.StringIO()
        log_flattening_diagnostics(
            output, 5, _Scalar(1.0), _Scalar(2.0), _Scalar(3.0)
        )
        self.assertEqual(
            output.getvalue(),
            "[FlatGS iter=5] local_loss=1.00000000 "
            "local_mean_min_scale=2.00000000 "
            "local_min_to_mid_ratio=3.00000000\n",
        )

    def test_scene_sampler_uses_supplied_context(self):
        context = RuntimeContext(args=Namespace(local_sampling=False))
        dataset = SceneDataset([_Camera(0), _Camera(1)], context)
        cameras, nearest = dataset.get_batched_cameras(2, shuffle=False)
        self.assertEqual([camera.uid for camera in cameras], [0, 1])
        self.assertEqual([camera.uid for camera in nearest], [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
