#!/usr/bin/env python3
"""Render, fuse, and evaluate BlitzGS geometry on canonical datasets."""

from __future__ import annotations

import json
import hashlib
import math
import os
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from arguments import (
    AuxiliaryParams,
    BenchmarkParams,
    DebugParams,
    DistributionParams,
    ModelParams,
    OptimizationParams,
    PipelineParams,
    get_combined_args,
)
from gaussian_renderer.pipeline import _build_plane_attributes
from scene.canonical_reader import _read_cameras
from scene.dataset_readers import CameraInfo
from scene.gaussian_model import GaussianModel
from scene.manager import Scene
from utils.general_utils import init_distributed, safe_state
from utils.geometry_benchmark import (
    _import_open3d,
    decode_depth,
    depth_to_world_points,
    evaluate_point_clouds,
    fuse_tsdf,
    load_asset_reference,
    post_process_mesh,
    sample_mesh_surface,
    update_priority_sample,
    write_point_cloud,
)
from utils.geometry_contract import (
    checkpoint_fingerprint,
    contract_fingerprint,
    discover_geometry_reference,
    file_sha256,
)
from utils.graphics_utils import fov2focal, getWorld2View2
from utils.system_utils import searchForMaxIteration

CACHE_VERSION = 5


def _close_process_group():
    """Release distributed render workers before rank-zero CPU post-processing."""
    if dist.is_initialized():
        dist.destroy_process_group()


def _rank_zero_value(context, label, compute):
    """Compute on rank zero and propagate either the value or its error."""
    payload = [None, None]
    if context.distributed.global_rank == 0:
        try:
            payload[0] = compute()
        except Exception as exc:
            payload[1] = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        dist.broadcast_object_list(payload, src=0, device=context.device)
    if payload[1] is not None:
        raise RuntimeError(f"{label} failed on rank 0: {payload[1]}")
    return payload[0]


def _load_protocol(path, manifest):
    protocol_path = Path(path).resolve()
    try:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read geometry protocol '{protocol_path}': {exc}") from exc
    required = {
        "schema_version", "name", "dataset", "scene", "threshold_unit", "thresholds",
        "alignment", "tsdf_voxel_size", "sdf_trunc", "alpha_threshold",
        "mesh_clusters", "max_points", "seed", "eval_voxel_size",
        "render_resolution", "surface_samples_per_voxel",
    }
    missing = sorted(required - set(protocol))
    if missing:
        raise ValueError(f"Geometry protocol misses fields: {missing}")
    if protocol["schema_version"] != 1 or protocol["threshold_unit"] != "scene_unit":
        raise ValueError("Only scene-unit geometry protocol schema v1 is supported")
    if (
        isinstance(protocol["render_resolution"], bool)
        or not isinstance(protocol["render_resolution"], int)
        or protocol["render_resolution"] <= 0
    ):
        raise ValueError("Geometry protocol render_resolution must be a positive integer")
    sampling_density = protocol["surface_samples_per_voxel"]
    if (
        isinstance(sampling_density, bool)
        or not isinstance(sampling_density, (int, float))
        or not math.isfinite(float(sampling_density))
        or float(sampling_density) <= 0
    ):
        raise ValueError(
            "Geometry protocol surface_samples_per_voxel must be finite and positive"
        )
    if protocol["dataset"] != manifest.get("dataset") or protocol["scene"] != manifest.get("scene"):
        raise ValueError(
            f"Protocol {protocol['name']} targets {protocol['dataset']}/{protocol['scene']}, "
            f"not {manifest.get('dataset')}/{manifest.get('scene')}"
        )
    return protocol, file_sha256(protocol_path), protocol_path


def _apply_protocol(args, protocol):
    for key in (
        "thresholds", "alignment", "tsdf_voxel_size", "sdf_trunc",
        "alpha_threshold", "mesh_clusters", "max_points", "seed", "eval_voxel_size",
        "surface_samples_per_voxel",
    ):
        setattr(args, key, protocol[key])
    args.resolution = protocol["render_resolution"]
    args.protocol_depth_trunc = protocol.get("depth_trunc")


def _comparability_reasons(args):
    reasons = []
    if args.allow_unsafe_reference_overrides:
        reasons.append("unsafe reference or protocol overrides enabled")
    if args.reference_view_limit > 0:
        reasons.append(f"reference views limited to {args.reference_view_limit}")
    if getattr(args, "num_train_cameras", -1) >= 0:
        reasons.append(f"fusion views limited to {args.num_train_cameras}")
    return reasons


def _cuda_args(args, context):
    return {
        "mode": "test",
        "world_size": str(context.distributed.world_size),
        "global_rank": str(context.distributed.global_rank),
        "local_rank": str(context.distributed.local_rank),
        "mp_world_size": "1",
        "mp_rank": "0",
        "log_folder": args.model_path,
        "log_interval": "1",
        "iteration": "-1",
        "avoid_pixel_all2all": False,
        "stats_collector": {},
    }


@torch.no_grad()
def render_plane_depth(camera, gaussians, pipeline, args, context, iteration):
    from diff_gaussian_rasterization_f import GaussianRasterizer

    tanfovx = math.tan(camera.FoVx * 0.5)
    tanfovy = math.tan(camera.FoVy * 0.5)
    settings = SimpleNamespace(
        image_height=int(camera.image_height), image_width=int(camera.image_width),
        tanfovx=tanfovx, tanfovy=tanfovy,
        bg=torch.zeros(3, dtype=torch.float32, device="cuda"),
        scale_modifier=1.0, viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform, sh_degree=gaussians.active_sh_degree,
        campos=camera.camera_center, prefiltered=False, render_geo=True,
        debug=bool(pipeline.debug),
    )
    rasterizer = GaussianRasterizer(settings)
    xyz, scales, rotations, features, opacity = _full_gaussian_inputs(gaussians)
    means2d, rgb, conic, radii, depths = rasterizer.preprocess_gaussians(
        means3D=xyz, scales=scales, rotations=rotations,
        shs=features, opacities=opacity,
        cuda_args=_cuda_args(args, context),
    )
    tile_y = (camera.image_height + 15) // 16
    tile_x = (camera.image_width + 15) // 16
    compute = torch.ones((tile_y, tile_x), dtype=torch.bool, device="cuda")
    all_map = _build_plane_attributes(camera, xyz, scales, rotations)
    _, _, _, _, _, out_map, plane_depth = rasterizer.render_gaussians(
        means2D=means2d.contiguous(),
        means2D_abs=torch.zeros_like(xyz),
        conic_opacity=conic.contiguous(), rgb=rgb.contiguous(),
        all_map=all_map, depths=depths.contiguous(), radii=radii.contiguous(),
        compute_locally=compute, extended_compute_locally=compute,
        cuda_args=_cuda_args(args, context),
    )
    depth = plane_depth.squeeze(0)
    alpha = out_map[3]
    valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(alpha)
    depth = torch.where(valid, depth, torch.zeros_like(depth))
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    return depth.cpu().numpy().astype(np.float32), alpha.cpu().numpy().astype(np.float32)


def _full_gaussian_inputs(gaussians):
    """Select the complete checkpoint, matching RGB evaluation semantics."""
    return (
        gaussians.get_xyz,
        gaussians.get_scaling,
        gaussians.get_rotation,
        gaussians.get_features,
        gaussians.get_opacity,
    )


def _camera_record(camera, cache_path):
    intrinsic = np.array([
        [camera.Fx, 0.0, camera.Cx],
        [0.0, camera.Fy, camera.Cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    world_to_camera = camera.world_view_transform.detach().cpu().numpy().T
    return {
        "frame_id": camera.image_name,
        "path": str(cache_path.resolve()),
        "intrinsic": intrinsic.tolist(),
        "world_to_camera": world_to_camera.tolist(),
    }


def _camera_fingerprint(record, dataset_fingerprint, checkpoint_fingerprint,
                        protocol_fingerprint):
    payload = {
        "frame_id": record["frame_id"],
        "intrinsic": record["intrinsic"],
        "world_to_camera": record["world_to_camera"],
        "dataset_fingerprint": dataset_fingerprint,
        "checkpoint_fingerprint": checkpoint_fingerprint,
        "protocol_fingerprint": protocol_fingerprint,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def render_depth_cache(cameras, gaussians, pipeline, output_dir, args, context, iteration,
                       dataset_fingerprint, checkpoint_fingerprint, protocol_fingerprint):
    output_dir.mkdir(parents=True, exist_ok=True)
    rank = context.distributed.global_rank
    world_size = context.distributed.world_size
    local = list(range(rank, len(cameras), world_size))
    progress = tqdm(local, desc=f"Depth render rank {rank}", disable=rank != 0)
    for index in progress:
        camera = cameras[index]
        cache_path = output_dir / f"{camera.image_name}.npz"
        record = _camera_record(camera, cache_path)
        camera_fingerprint = _camera_fingerprint(
            record, dataset_fingerprint, checkpoint_fingerprint, protocol_fingerprint
        )
        if cache_path.is_file() and not args.force_render:
            try:
                with np.load(cache_path) as cache:
                    valid_cache = (
                        int(cache["cache_version"]) == CACHE_VERSION
                        and int(cache["iteration"]) == iteration
                        and cache["depth"].shape == (camera.image_height, camera.image_width)
                        and cache["alpha"].shape == (camera.image_height, camera.image_width)
                        and str(cache["camera_fingerprint"].item()) == camera_fingerprint
                    )
                if valid_cache:
                    continue
            except (KeyError, OSError, ValueError):
                pass
        depth, alpha = render_plane_depth(camera, gaussians, pipeline, args, context, iteration)
        temporary = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary, depth=depth, alpha=alpha,
            cache_version=np.int32(CACHE_VERSION), iteration=np.int64(iteration),
            camera_fingerprint=np.asarray(camera_fingerprint),
        )
        os.replace(temporary, cache_path)
    if dist.is_initialized():
        dist.barrier()
    records = [_camera_record(camera, output_dir / f"{camera.image_name}.npz") for camera in cameras]
    missing = [record["path"] for record in records if not Path(record["path"]).is_file()]
    if missing:
        raise RuntimeError(f"Depth cache is incomplete; first missing file: {missing[0]}")
    return records


def _reference_camera_records(scene_root, split, manifest):
    split_root = Path(scene_root).resolve() / manifest["splits"][split]
    cameras = _read_cameras(split_root, split, CameraInfo)
    records = []
    for camera in cameras:
        intrinsic = np.array([
            [fov2focal(camera.FovX, camera.width), 0.0, camera.width * 0.5],
            [0.0, fov2focal(camera.FovY, camera.height), camera.height * 0.5],
            [0.0, 0.0, 1.0],
        ])
        records.append((camera.image_name, intrinsic, getWorld2View2(camera.R, camera.T)))
    return records


def build_reference_points(scene_root, reference, manifest, max_points,
                           seed, output_path, eval_voxel_size,
                           surface_samples_per_voxel, view_limit=-1):
    if reference.reference_type != "depth_sequence":
        points = load_asset_reference(
            reference, eval_voxel_size, surface_samples_per_voxel,
            max_points, seed,
        )
        write_point_cloud(output_path, points)
        return points
    rng = np.random.default_rng(seed)
    sampled = priorities = None
    records = _reference_camera_records(scene_root, reference.split, manifest)
    if view_limit > 0:
        records = records[:view_limit]
    for frame_id, intrinsic, world_to_camera in tqdm(records, desc="Reference depth"):
        depth_path = reference.directory / f"{frame_id}{reference.extension}"
        if not depth_path.is_file():
            raise FileNotFoundError(f"Missing reference depth for frame {frame_id}: {depth_path}")
        depth = decode_depth(depth_path, reference)
        points = depth_to_world_points(depth, intrinsic, world_to_camera)
        sampled, priorities = update_priority_sample(sampled, priorities, points, max_points, rng)
    if sampled is None or len(sampled) == 0:
        raise ValueError("Reference depths produced no valid 3D points")
    write_point_cloud(output_path, sampled)
    return sampled


def _depth_truncation(reference, explicit):
    if explicit is not None:
        return explicit
    if reference.valid_max is not None:
        return float(reference.valid_max)
    raise ValueError("The selected reference has no depth valid_range.max; its protocol must supply --depth-trunc")


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def run(args, model_params, pipeline, context):
    if not torch.cuda.is_available():
        raise RuntimeError("Prediction depth rendering requires CUDA")
    torch.cuda.set_device(context.distributed.local_rank)
    context.device = torch.device("cuda", context.distributed.local_rank)
    args.distributed_dataset_storage = False
    args.local_sampling = False
    args.skip_camera_images = True
    args.eval = False
    args.split = args.fusion_split
    args.source_path = model_params.source_path

    reference, dataset_manifest = discover_geometry_reference(
        args.source_path, args.reference_id
    )
    declared_reference_scale = reference.scale
    explicit_depth_trunc = args.depth_trunc
    if explicit_depth_trunc is not None and not args.allow_unsafe_reference_overrides:
        raise ValueError("--depth-trunc requires --allow-unsafe-reference-overrides")
    if args.reference_depth_scale is not None:
        if not args.allow_unsafe_reference_overrides:
            raise ValueError(
                "--reference-depth-scale requires --allow-unsafe-reference-overrides"
            )
        if reference.reference_type != "depth_sequence":
            raise ValueError("A depth-scale override requires a depth_sequence reference")
        reference = replace(reference, scale=float(args.reference_depth_scale))
    if args.protocol:
        protocol, protocol_fingerprint, protocol_path = _load_protocol(
            args.protocol, dataset_manifest
        )
        _apply_protocol(args, protocol)
    elif args.allow_unsafe_reference_overrides:
        protocol = {"name": "ad_hoc", "threshold_unit": "scene_unit"}
        protocol_path = None
        protocol_fingerprint = hashlib.sha256(json.dumps({
            "thresholds": args.thresholds, "alignment": args.alignment,
            "tsdf_voxel_size": args.tsdf_voxel_size, "sdf_trunc": args.sdf_trunc,
            "alpha_threshold": args.alpha_threshold, "mesh_clusters": args.mesh_clusters,
            "max_points": args.max_points, "seed": args.seed,
            "eval_voxel_size": args.eval_voxel_size,
            "render_resolution": args.resolution,
            "surface_samples_per_voxel": args.surface_samples_per_voxel,
        }, sort_keys=True).encode("utf-8")).hexdigest()
    else:
        raise ValueError("Formal geometry benchmarking requires --protocol")
    if any(float(value) <= 0 for value in args.thresholds):
        raise ValueError("Geometry thresholds must all be positive")
    if args.eval_voxel_size <= 0 or args.surface_samples_per_voxel <= 0:
        raise ValueError("Geometry voxel size and surface sampling density must be positive")
    comparability_reasons = _comparability_reasons(args)
    comparable = not comparability_reasons
    dataset_fingerprint = _rank_zero_value(
        context,
        "Dataset fingerprint",
        lambda: contract_fingerprint(
            Path(args.source_path), reference, dataset_manifest
        ),
    )

    iteration = args.iteration
    if iteration == -1:
        iteration = searchForMaxIteration(str(Path(args.model_path) / "point_cloud"))
    ply_path = Path(args.model_path) / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(f"Cannot find trained point cloud: {ply_path}")
    checkpoint_hash = _rank_zero_value(
        context,
        "Checkpoint fingerprint",
        lambda: checkpoint_fingerprint(ply_path),
    )
    args.load_ply_path = str(ply_path)
    model_params.load_ply_path = str(ply_path)
    model_params.split = args.fusion_split
    model_params.eval = False

    gaussians = GaussianModel(model_params.sh_degree, context)
    scene = Scene(
        args, gaussians, context, load_iteration=None, shuffle=False,
        read_only=True, compute_nearest=False,
    )
    cameras = scene.getTrainCameras()
    geometry_name = "geometry" if not args.run_name else f"geometry_{args.run_name}"
    geometry_dir = (
        Path(args.model_path) / "test" / f"ours_{iteration}" / geometry_name
    ).resolve()
    depth_dir = geometry_dir / f"depth_{args.fusion_split}"
    records = render_depth_cache(
        cameras, gaussians, pipeline, depth_dir, args, context, iteration,
        dataset_fingerprint, checkpoint_hash, protocol_fingerprint,
    )

    # render_depth_cache ends with a barrier, and no later stage needs
    # collectives. Release all workers before rank zero starts potentially long
    # TSDF fusion and point-cloud evaluation.
    _close_process_group()

    if context.distributed.global_rank != 0:
        return
    manifest_records = [
        {**record, "path": Path(record["path"]).name} for record in records
    ]
    _write_json(depth_dir / "manifest.json", {
        "schema_version": 2,
        "representation": "z_depth",
        "unit": "scene_unit",
        "iteration": iteration,
        "cache_version": CACHE_VERSION,
        "split": args.fusion_split,
        "dataset_fingerprint": dataset_fingerprint,
        "checkpoint_fingerprint": checkpoint_hash,
        "protocol_fingerprint": protocol_fingerprint,
        "render_resolution": args.resolution,
        "records": manifest_records,
    })
    if args.render_only:
        print(f"Depth cache written to {depth_dir}")
        return

    protocol_depth_trunc = getattr(args, "protocol_depth_trunc", None)
    depth_trunc = _depth_truncation(
        reference,
        explicit_depth_trunc if explicit_depth_trunc is not None else protocol_depth_trunc,
    )
    mesh_path = geometry_dir / "fuse.ply"
    mesh = fuse_tsdf(
        records, mesh_path, args.tsdf_voxel_size, args.sdf_trunc,
        depth_trunc, args.alpha_threshold,
    )
    post_path = geometry_dir / "fuse_post.ply"
    o3d = _import_open3d()
    post_mesh = post_process_mesh(mesh, args.mesh_clusters)
    if not o3d.io.write_triangle_mesh(str(post_path), post_mesh, write_ascii=False):
        raise OSError(f"Failed to write post-processed mesh: {post_path}")

    reference_label = reference.split or reference.reference_id
    reference_path = geometry_dir / f"reference_{reference_label}.ply"
    reference_points = build_reference_points(
        args.source_path, reference, dataset_manifest,
        args.max_points, args.seed, reference_path,
        args.eval_voxel_size, args.surface_samples_per_voxel,
        args.reference_view_limit,
    )
    prediction = sample_mesh_surface(
        post_mesh, args.eval_voxel_size, args.surface_samples_per_voxel,
        args.max_points, args.seed,
    )
    result = evaluate_point_clouds(
        prediction, reference_points, args.thresholds, args.eval_voxel_size,
        args.alignment, args.max_points, args.seed,
    )
    result.update({
        "protocol": {
            "family": "CityGaussianV2-style mesh-to-reference-point-cloud",
            "name": protocol["name"],
            "path": None if protocol_path is None else str(protocol_path),
            "sha256": protocol_fingerprint,
        },
        "comparable": comparable,
        "comparability_reasons": comparability_reasons,
        "model_path": str(Path(args.model_path).resolve()),
        "scene_root": str(Path(args.source_path).resolve()),
        "iteration": iteration,
        "fusion_split": args.fusion_split,
        "dataset": dataset_manifest.get("dataset"),
        "scene": dataset_manifest.get("scene"),
        "dataset_contract_version": 2,
        "dataset_fingerprint": dataset_fingerprint,
        "checkpoint_fingerprint": checkpoint_hash,
        "reference_split": reference.split,
        "reference_id": reference.reference_id,
        "reference_type": reference.reference_type,
        "reference_metadata": str(reference.metadata_path),
        "reference_depth_scale": None if reference.reference_type != "depth_sequence" else {
            "metadata": declared_reference_scale, "effective": reference.scale,
        },
        "threshold_unit": "scene_unit",
        "thresholds": [float(v) for v in args.thresholds],
        "tsdf": {
            "voxel_size": args.tsdf_voxel_size,
            "sdf_trunc": args.sdf_trunc,
            "depth_trunc": depth_trunc,
            "alpha_threshold": args.alpha_threshold,
            "mesh_clusters": args.mesh_clusters,
        },
        "evaluation_voxel_size": args.eval_voxel_size,
        "surface_sampling": {
            "samples_per_voxel_area": args.surface_samples_per_voxel,
            "max_points": args.max_points,
            "prediction_samples_before_voxelization": len(prediction),
            "reference_samples_before_voxelization": len(reference_points),
        },
        "render_resolution": args.resolution,
        "seed": args.seed,
        "run_name": args.run_name,
        "artifacts": {
            "depth_manifest": str(depth_dir / "manifest.json"),
            "mesh": str(mesh_path),
            "post_mesh": str(post_path),
            "reference_point_cloud": str(reference_path),
        },
    })
    result_suffix = "" if not args.run_name else f"_{args.run_name}"
    result_path = Path(args.model_path) / f"geometry_results_{reference_label}{result_suffix}.json"
    _write_json(result_path, result)
    print(json.dumps(result["metrics"], indent=2))
    print(f"Geometry benchmark written to {result_path}")


def build_parser():
    parser = ArgumentParser(description="CityGaussianV2-style geometry benchmark")
    AuxiliaryParams(parser)
    model = ModelParams(parser, sentinel=True)
    OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    DistributionParams(parser)
    BenchmarkParams(parser)
    DebugParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--fusion-split", default="train")
    parser.add_argument("--reference-id", default=None)
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--reference-depth-scale", type=float, default=None)
    parser.add_argument("--reference-view-limit", type=int, default=-1)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--alignment", choices=("none", "icp"), default="none")
    parser.add_argument("--tsdf-voxel-size", type=float, default=0.05)
    parser.add_argument("--sdf-trunc", type=float, default=0.2)
    parser.add_argument("--depth-trunc", type=float, default=None)
    parser.add_argument("--eval-voxel-size", type=float, default=None)
    parser.add_argument("--alpha-threshold", type=float, default=0.5)
    parser.add_argument("--mesh-clusters", type=int, default=1000)
    parser.add_argument("--max-points", type=int, default=20_480_000)
    parser.add_argument("--surface-samples-per-voxel", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-render", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--allow-unsafe-reference-overrides", action="store_true")
    return parser, model, pipeline


if __name__ == "__main__":
    parser, model_group, pipeline_group = build_parser()
    args = get_combined_args(parser)
    args.reference_id = getattr(args, "reference_id", None)
    args.reference_depth_scale = getattr(args, "reference_depth_scale", None)
    args.depth_trunc = getattr(args, "depth_trunc", None)
    args.eval_voxel_size = getattr(args, "eval_voxel_size", None)
    if args.eval_voxel_size is None:
        args.eval_voxel_size = min(args.thresholds) * 0.5
    if any(v <= 0 for v in args.thresholds):
        parser.error("--thresholds must all be positive")
    context = init_distributed(args)
    if not torch.cuda.is_available():
        parser.error("geometry prediction rendering requires CUDA")
    context.device = torch.device("cuda", context.distributed.local_rank)
    torch.cuda.set_device(context.device)
    safe_state(args.quiet, context)
    try:
        run(args, model_group.extract(args), pipeline_group.extract(args), context)
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _close_process_group()
