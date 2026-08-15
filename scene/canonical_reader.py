from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData

from scene.colmap_loader import (
    qvec2rotmat,
    read_extrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_binary,
    read_intrinsics_text,
    read_points3D_binary,
    read_points3D_text,
)
from scene.gaussian_model import BasicPointCloud
from utils.graphics_utils import focal2fov, getWorld2View2


class DatasetContractError(RuntimeError):
    pass


SUPPORTED_SCHEMA_VERSIONS = (1, 2)


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetContractError(f"Cannot read '{path}': {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetContractError(f"Expected a JSON object in '{path}'")
    return value


def _resolve_split(scene_root: Path, split: str) -> Path:
    manifest_path = scene_root / "dataset.json"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise DatasetContractError(
            f"Unsupported dataset schema_version in '{manifest_path}': "
            f"{manifest.get('schema_version')!r}"
        )
    if manifest.get("camera_format") != "colmap":
        raise DatasetContractError("Canonical schemas v1/v2 require camera_format='colmap'")
    if manifest.get("camera_convention") != "opencv":
        raise DatasetContractError("Canonical schemas v1/v2 require camera_convention='opencv'")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or split not in splits:
        declared = sorted(splits) if isinstance(splits, dict) else []
        raise DatasetContractError(
            f"Split '{split}' is not declared by '{manifest_path}'; declared={declared}"
        )
    relative_path = splits[split]
    if not isinstance(relative_path, str) or not relative_path:
        raise DatasetContractError(f"Split '{split}' has an invalid path: {relative_path!r}")
    split_root = (scene_root / relative_path).resolve()
    try:
        split_root.relative_to(scene_root)
    except ValueError as exc:
        raise DatasetContractError(
            f"Split '{split}' resolves outside the scene root: {relative_path!r}"
        ) from exc
    if not split_root.is_dir():
        raise DatasetContractError(f"Missing split directory: {split_root}")
    return split_root


def _require_rgb_ready(scene_root: Path) -> None:
    report_path = scene_root / "conversion_report.json"
    report = _read_json(report_path)
    if report.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise DatasetContractError(
            f"Unsupported conversion report schema in '{report_path}'"
        )
    validation = report.get("validation")
    if not isinstance(validation, dict):
        raise DatasetContractError(f"Missing validation result in '{report_path}'")
    if validation.get("contract_valid") is not True or validation.get("rgb_ready") is not True:
        raise DatasetContractError(
            f"Scene is not contract-valid and RGB-ready according to '{report_path}'"
        )


def _read_colmap_model(model_root: Path):
    binary = (model_root / "cameras.bin", model_root / "images.bin")
    text = (model_root / "cameras.txt", model_root / "images.txt")
    if all(path.is_file() for path in binary):
        return read_intrinsics_binary(binary[0]), read_extrinsics_binary(binary[1])
    if all(path.is_file() for path in text):
        return read_intrinsics_text(text[0]), read_extrinsics_text(text[1])
    raise DatasetContractError(f"No complete COLMAP camera model found in '{model_root}'")


def _camera_fov(intrinsic, split_root: Path) -> tuple[float, float]:
    params = np.asarray(intrinsic.params, dtype=np.float64)
    if intrinsic.model == "SIMPLE_PINHOLE" and len(params) == 3:
        fx = fy = params[0]
        cx, cy = params[1:3]
    elif intrinsic.model == "PINHOLE" and len(params) == 4:
        fx, fy, cx, cy = params
    else:
        raise DatasetContractError(
            f"Unsupported camera model in '{split_root}': {intrinsic.model}. "
            "RGB training supports undistorted PINHOLE and SIMPLE_PINHOLE cameras."
        )
    expected = np.array([intrinsic.width / 2.0, intrinsic.height / 2.0])
    if not np.allclose([cx, cy], expected, rtol=0.0, atol=1e-4):
        raise DatasetContractError(
            f"Camera {intrinsic.id} has off-center principal point {(cx, cy)}; "
            f"the current BlitzGS projection requires {tuple(expected)}"
        )
    if not np.all(np.isfinite([fx, fy])) or fx <= 0 or fy <= 0:
        raise DatasetContractError(f"Camera {intrinsic.id} has invalid focal lengths")
    return focal2fov(fy, intrinsic.height), focal2fov(fx, intrinsic.width)


def _read_frames(split_root: Path) -> list[dict]:
    manifest_path = split_root / "frames.json"
    manifest = _read_json(manifest_path)
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise DatasetContractError(f"'{manifest_path}' must contain a non-empty frames array")
    return frames


def _read_cameras(split_root: Path, split: str, camera_info_type) -> list:
    frames_manifest = _read_json(split_root / "frames.json")
    if frames_manifest.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS or frames_manifest.get("split") != split:
        raise DatasetContractError(
            f"Invalid schema_version or split in '{split_root / 'frames.json'}'"
        )
    frames = _read_frames(split_root)
    intrinsics, extrinsics = _read_colmap_model(split_root / "sparse" / "0")
    by_name = {entry.name: entry for entry in extrinsics.values()}
    if len(by_name) != len(extrinsics):
        raise DatasetContractError(f"Duplicate COLMAP image names in '{split_root}'")

    manifest_names = []
    frame_ids = set()
    cameras = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise DatasetContractError(f"Invalid frame record at index {index} in '{split_root}'")
        frame_id = frame.get("frame_id")
        image_value = frame.get("image")
        if not isinstance(frame_id, str) or not frame_id or frame_id in frame_ids:
            raise DatasetContractError(f"Invalid or duplicate frame_id {frame_id!r} in '{split_root}'")
        if not isinstance(image_value, str):
            raise DatasetContractError(f"Frame '{frame_id}' has no valid image path")
        image_relative = Path(image_value)
        if image_relative.is_absolute() or ".." in image_relative.parts:
            raise DatasetContractError(f"Frame '{frame_id}' has an unsafe image path: {image_value!r}")
        image_path = split_root / image_relative
        if not image_path.is_file():
            raise DatasetContractError(f"Missing image for frame '{frame_id}': {image_path}")
        image_name = image_relative.name
        if image_name in manifest_names:
            raise DatasetContractError(
                f"Duplicate manifest image '{image_name}' in '{split_root}'"
            )
        extrinsic = by_name.get(image_name)
        if extrinsic is None:
            raise DatasetContractError(
                f"Frame '{frame_id}' image '{image_name}' has no matching COLMAP entry"
            )
        intrinsic = intrinsics.get(extrinsic.camera_id)
        if intrinsic is None:
            raise DatasetContractError(
                f"COLMAP image '{image_name}' references unknown camera {extrinsic.camera_id}"
            )
        fov_y, fov_x = _camera_fov(intrinsic, split_root)
        with Image.open(image_path) as image:
            width, height = image.size
        if (width, height) != (intrinsic.width, intrinsic.height):
            raise DatasetContractError(
                f"Image/camera dimension mismatch for '{image_path}': "
                f"image={(width, height)}, camera={(intrinsic.width, intrinsic.height)}"
            )
        cameras.append(camera_info_type(
            uid=extrinsic.id,
            R=np.transpose(qvec2rotmat(extrinsic.qvec)),
            T=np.asarray(extrinsic.tvec),
            FovY=fov_y,
            FovX=fov_x,
            image=None,
            image_path=str(image_path),
            image_name=frame_id,
            depth_params=None,
            width=width,
            height=height,
        ))
        frame_ids.add(frame_id)
        manifest_names.append(image_name)

    if set(manifest_names) != set(by_name):
        raise DatasetContractError(
            f"Manifest/COLMAP image mismatch in '{split_root}': "
            f"manifest={len(set(manifest_names))}, COLMAP={len(by_name)}"
        )
    return cameras


def _read_ply(path: Path) -> BasicPointCloud:
    vertices = PlyData.read(path)["vertex"]
    points = np.column_stack([vertices[axis] for axis in ("x", "y", "z")])
    names = set(vertices.data.dtype.names or ())
    if {"red", "green", "blue"}.issubset(names):
        colors = np.column_stack([vertices[channel] for channel in ("red", "green", "blue")]) / 255.0
    else:
        raise DatasetContractError(f"Point cloud has no RGB colors: {path}")
    return BasicPointCloud(points=points, colors=colors, normals=np.zeros_like(points))


def _read_point_cloud(model_root: Path, required: bool) -> tuple[BasicPointCloud | None, str]:
    binary = model_root / "points3D.bin"
    text = model_root / "points3D.txt"
    ply = model_root / "points3D.ply"
    try:
        if binary.is_file():
            xyz, rgb, _ = read_points3D_binary(binary)
            pcd = BasicPointCloud(xyz, rgb / 255.0, np.zeros_like(xyz))
            source = binary
        elif text.is_file() and text.stat().st_size > 0:
            xyz, rgb, _ = read_points3D_text(text)
            pcd = BasicPointCloud(xyz, rgb / 255.0, np.zeros_like(xyz))
            source = text
        elif ply.is_file():
            pcd = _read_ply(ply)
            source = ply
        elif required:
            raise DatasetContractError(f"Training split has no initialization point cloud in '{model_root}'")
        else:
            return None, ""
    except (OSError, ValueError) as exc:
        raise DatasetContractError(f"Cannot read point cloud in '{model_root}': {exc}") from exc
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    if len(points) == 0 or not np.all(np.isfinite(points)):
        raise DatasetContractError(f"Point cloud is empty or contains non-finite positions: {source}")
    if colors.shape != points.shape or not np.all(np.isfinite(colors)):
        raise DatasetContractError(f"Point cloud has invalid colors: {source}")
    return pcd, str(source)


def _nerf_normalization(cameras: list) -> dict:
    centers = []
    for camera in cameras:
        world_to_camera = getWorld2View2(camera.R, camera.T)
        centers.append(np.linalg.inv(world_to_camera)[:3, 3:4])
    stacked = np.hstack(centers)
    center = np.mean(stacked, axis=1, keepdims=True)
    radius = float(np.max(np.linalg.norm(stacked - center, axis=0)) * 1.1)
    return {"translate": -center.flatten(), "radius": radius}


def read_canonical_scene(scene_root, split, eval_mode, camera_info_type, scene_info_type):
    scene_root = Path(scene_root).resolve()
    _require_rgb_ready(scene_root)
    split_root = _resolve_split(scene_root, split)
    cameras = _read_cameras(split_root, split, camera_info_type)
    if not eval_mode and split != "train":
        raise DatasetContractError(
            f"Optimization requires split='train', got {split!r}"
        )
    point_cloud_root = _resolve_split(scene_root, "train") if eval_mode else split_root
    point_cloud, point_cloud_path = _read_point_cloud(
        point_cloud_root / "sparse" / "0", required=True
    )
    return scene_info_type(
        point_cloud=point_cloud,
        train_cameras=list(cameras),
        test_cameras=list(cameras) if eval_mode else [],
        nerf_normalization=_nerf_normalization(cameras),
        ply_path=point_cloud_path,
    )
