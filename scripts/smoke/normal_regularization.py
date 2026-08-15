#!/usr/bin/env python3

from argparse import Namespace
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from gaussian_renderer.contracts import RenderCameraResult
from gaussian_renderer.pipeline import _build_plane_attributes
from diff_gaussian_rasterization_f import GaussianRasterizer
from training.losses import _global_depth_strategy, compute_single_view_normal_loss
from utils.graphics_utils import getProjectionMatrix
from utils.runtime_context import RuntimeContext


class _Camera:
    def __init__(self, height=5, width=7):
        self.image_height = height
        self.image_width = width
        self.Fx = 8.0
        self.Fy = 8.0
        self.Cx = 0.5 * width
        self.Cy = 0.5 * height
        self.world_view_transform = torch.eye(4)
        self.original_image = torch.zeros((3, height, width), dtype=torch.uint8)

    def get_calib_matrix_nerf(self, scale=1.0):
        intrinsic = torch.tensor(
            [
                [self.Fx / scale, 0.0, self.Cx / scale],
                [0.0, self.Fy / scale, self.Cy / scale],
                [0.0, 0.0, 1.0],
            ]
        )
        return intrinsic, self.world_view_transform.t().contiguous()


class _Strategy:
    gpu_ids = [0]
    division_pos = [0, 1]


def _context(camera):
    context = RuntimeContext(args=Namespace())
    context.image_layout.height = camera.image_height
    context.image_layout.width = camera.image_width
    return context


def _options(strategy):
    return Namespace(
        single_view_normal_strategy=strategy,
        single_view_weight=0.015,
        wo_image_weight=False,
    )


class NormalRegularizationTest(unittest.TestCase):
    def _render_package(self, camera, normal):
        depth = torch.full((1, camera.image_height, camera.image_width), 2.0)
        alpha = torch.ones_like(depth)
        rendered_normal = normal.expand(3, camera.image_height, camera.image_width).clone()
        return RenderCameraResult(
            plane_depth=depth,
            rendered_normal=rendered_normal,
            rendered_alpha=alpha,
        )

    def test_constant_depth_matches_camera_facing_plane(self):
        camera = _Camera()
        normal = torch.tensor([0.0, 0.0, -1.0]).view(3, 1, 1)
        for strategy in ("global_depth", "local_depth"):
            package = self._render_package(camera, normal)
            loss = compute_single_view_normal_loss(
                camera, package, _Strategy(), _options(strategy), _context(camera)
            )
            self.assertTrue(torch.isfinite(loss))
            self.assertLess(loss.item(), 1e-7)

    def test_plane_attributes_use_smallest_camera_facing_axis(self):
        camera = _Camera()
        camera.camera_center = torch.zeros(3)
        xyz = torch.tensor([[0.0, 0.0, 2.0]])
        scales = torch.tensor([[3.0, 2.0, 1.0]])
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        attributes = _build_plane_attributes(camera, xyz, scales, rotations)
        expected = torch.tensor([[0.0, 0.0, -1.0, 1.0, 2.0]])
        self.assertTrue(torch.allclose(attributes, expected))

    def test_rendered_normal_receives_gradient(self):
        camera = _Camera()
        package = self._render_package(camera, torch.zeros((3, 1, 1)))
        package.rendered_normal.requires_grad_()
        loss = compute_single_view_normal_loss(
            camera,
            package,
            _Strategy(),
            _options("global_depth"),
            _context(camera),
        )
        loss.backward()
        self.assertIsNotNone(package.rendered_normal.grad)
        self.assertTrue(torch.isfinite(package.rendered_normal.grad).all())
        self.assertGreater(package.rendered_normal.grad.abs().sum().item(), 0.0)

    def test_global_depth_discards_non_owned_overlap_before_collective(self):
        camera = _Camera(height=5, width=7)
        camera.original_image = camera.original_image[:, :2]
        context = _context(camera)
        context.image_layout.block_y = 2
        context.distributed.world_size = 2
        context.distributed.global_rank = 0
        context.distributed.default_group = object()
        strategy = SimpleNamespace(gpu_ids=[0, 1], division_pos=[0, 1, 3])
        depth = torch.full((1, 5, 7), 2.0, requires_grad=True)
        package = RenderCameraResult(plane_depth=depth)

        def differentiable_collective(value, **_kwargs):
            expected = torch.zeros_like(value)
            expected[:, :2] = 2.0
            self.assertTrue(torch.equal(value, expected))
            return value

        with mock.patch(
            "training.losses.dist_func.all_reduce", side_effect=differentiable_collective
        ), mock.patch("training.losses.dist.all_reduce"):
            depth_normal, _, valid = _global_depth_strategy(
                camera, package, strategy, context
            )

        self.assertEqual(valid.sum().item(), 2 * camera.image_width)
        depth_normal.sum().backward()
        self.assertEqual(depth.grad[:, 2:].abs().sum().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA rasterizer test requires a GPU")
    def test_geometry_only_rasterizer_loss_reaches_gaussian_inputs(self):
        device = torch.device("cuda")
        height = width = 16
        settings = SimpleNamespace(
            image_height=height,
            image_width=width,
            tanfovx=1.0,
            tanfovy=1.0,
            bg=torch.zeros(3, device=device),
            viewmatrix=torch.eye(4, device=device),
            campos=torch.zeros(3, device=device),
            render_geo=True,
            debug=True,
        )
        rasterizer = GaussianRasterizer(settings)
        means2d = torch.tensor([[7.5, 8.0]], device=device, requires_grad=True)
        means2d_abs = torch.zeros((1, 3), device=device, requires_grad=True)
        conic_opacity = torch.tensor(
            [[0.12, 0.01, 0.09, 0.65]], device=device, requires_grad=True
        )
        rgb = torch.zeros((1, 3), device=device, requires_grad=True)
        all_map = torch.tensor(
            [[0.15, -0.05, -0.98, 1.0, 2.0]], device=device, requires_grad=True
        )
        depths = torch.tensor([2.0], device=device)
        radii = torch.tensor([7], device=device, dtype=torch.int32)
        compute_locally = torch.ones(1, device=device, dtype=torch.bool)
        cuda_args = {
            "mode": "train",
            "world_size": "1",
            "global_rank": "0",
            "local_rank": "0",
            "mp_world_size": "1",
            "mp_rank": "0",
            "log_folder": "",
            "log_interval": "100",
            "iteration": "0",
            "avoid_pixel_all2all": False,
            "stats_collector": {},
        }

        outputs = rasterizer.render_gaussians(
            means2d,
            means2d_abs,
            conic_opacity,
            rgb,
            all_map,
            depths,
            radii,
            compute_locally,
            compute_locally,
            cuda_args,
        )
        rendered_all_map = outputs[5]
        x_weight = torch.linspace(0.2, 1.0, width, device=device).view(1, 1, width)
        y_weight = torch.linspace(1.0, 0.3, height, device=device).view(1, height, 1)
        geometry_loss = (rendered_all_map[2:3] * x_weight * y_weight).sum()
        geometry_loss.backward()

        for name, value in (
            ("all_map", all_map),
            ("conic_opacity", conic_opacity),
            ("means2d", means2d),
        ):
            self.assertIsNotNone(value.grad, name)
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            self.assertGreater(value.grad.abs().sum().item(), 0.0, name)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA rasterizer test requires a GPU")
    def test_geometry_only_loss_reaches_gaussian_parameters(self):
        device = torch.device("cuda")
        height = width = 16
        fov = 0.5 * math.pi
        settings = SimpleNamespace(
            image_height=height,
            image_width=width,
            tanfovx=math.tan(0.5 * fov),
            tanfovy=math.tan(0.5 * fov),
            bg=torch.zeros(3, device=device),
            scale_modifier=1.0,
            viewmatrix=torch.eye(4, device=device),
            projmatrix=getProjectionMatrix(0.01, 100.0, fov, fov).t().cuda(),
            sh_degree=0,
            campos=torch.zeros(3, device=device),
            prefiltered=False,
            render_geo=True,
            debug=True,
        )
        rasterizer = GaussianRasterizer(settings)
        xyz = torch.tensor([[0.05, -0.03, 2.0]], device=device, requires_grad=True)
        scales = torch.tensor([[0.32, 0.24, 0.10]], device=device, requires_grad=True)
        rotations = torch.tensor(
            [[1.0, 0.03, -0.02, 0.01]], device=device, requires_grad=True
        )
        shs = torch.zeros((1, 1, 3), device=device, requires_grad=True)
        opacity = torch.tensor([[0.65]], device=device, requires_grad=True)
        cuda_args = {
            "mode": "train", "world_size": "1", "global_rank": "0",
            "local_rank": "0", "mp_world_size": "1", "mp_rank": "0",
            "log_folder": "", "log_interval": "100", "iteration": "0",
            "avoid_pixel_all2all": False, "stats_collector": {},
        }

        means2d, rgb, conic_opacity, radii, depths = rasterizer.preprocess_gaussians(
            xyz, scales, rotations, shs, opacity, cuda_args
        )
        camera = SimpleNamespace(
            camera_center=settings.campos,
            world_view_transform=settings.viewmatrix,
        )
        all_map = _build_plane_attributes(camera, xyz, scales, rotations)
        outputs = rasterizer.render_gaussians(
            means2d,
            torch.zeros_like(xyz, requires_grad=True),
            conic_opacity,
            rgb,
            all_map,
            depths,
            radii,
            torch.ones(1, device=device, dtype=torch.bool),
            torch.ones(1, device=device, dtype=torch.bool),
            cuda_args,
        )
        rendered_all_map = outputs[5]
        x_weight = torch.linspace(0.1, 1.0, width, device=device).view(1, 1, width)
        y_weight = torch.linspace(1.0, 0.2, height, device=device).view(1, height, 1)
        loss = (
            rendered_all_map[2:3] * x_weight * y_weight
            + 0.3 * rendered_all_map[0:1] * y_weight
        ).sum()
        loss.backward()

        for name, value in (
            ("xyz", xyz),
            ("scales", scales),
            ("rotations", rotations),
            ("opacity", opacity),
        ):
            self.assertIsNotNone(value.grad, name)
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            self.assertGreater(value.grad.abs().sum().item(), 0.0, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
