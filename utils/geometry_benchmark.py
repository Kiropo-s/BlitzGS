"""CityGaussianV2-style geometry evaluation utilities.

The implementation follows the mesh-to-reference point protocol used by
CityGaussianV2 while keeping all coordinates in the canonical dataset's scene
units. Thresholds therefore have the same unit as camera translations/depths.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass(frozen=True)
class DepthPrior:
    root: Path
    metadata_path: Path
    directory: Path
    extension: str
    scale: float
    shift: float
    invalid: str


def _import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Geometry benchmarking requires open3d. Install the dependencies "
            "from environment.yml before running this stage."
        ) from exc
    return o3d


def discover_depth_prior(scene_root, split="test", prior_name=None) -> DepthPrior:
    priors_root = Path(scene_root).resolve() / split / "priors"
    if prior_name:
        candidates = [priors_root / prior_name / "metadata.json"]
    else:
        candidates = sorted(priors_root.glob("*/metadata.json"))

    valid = []
    errors = []
    for metadata_path in candidates:
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{metadata_path}: {exc}")
            continue
        depth = metadata.get("depth", {})
        if depth.get("readiness") != "geometry_ready":
            continue
        if depth.get("representation") != "z_depth":
            errors.append(f"{metadata_path}: only z_depth is supported")
            continue
        directory = metadata_path.parent / depth.get("directory", "depth")
        if not directory.is_dir():
            errors.append(f"{metadata_path}: missing depth directory {directory}")
            continue
        valid.append(DepthPrior(
            root=metadata_path.parent,
            metadata_path=metadata_path,
            directory=directory,
            extension=depth.get("extension", ".exr"),
            scale=float(depth.get("scale", 1.0)),
            shift=float(depth.get("shift", 0.0)),
            invalid=depth.get("invalid", "non_finite_or_non_positive"),
        ))

    if len(valid) != 1:
        detail = "; ".join(errors) if errors else "no geometry_ready z_depth prior"
        if len(valid) > 1:
            detail = "multiple candidates: " + ", ".join(p.root.name for p in valid)
        raise ValueError(
            f"Expected one usable depth prior under {priors_root}, found {len(valid)} ({detail}). "
            "Use --reference-prior to select one explicitly."
        )
    return valid[0]


def decode_depth(path, prior: DepthPrior) -> np.ndarray:
    if Path(path).suffix.lower() == ".exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"Cannot decode depth image: {path}")
    if depth.ndim == 3:
        # OpenCV exposes MatrixCity depth EXRs as RGBA: RGB carries the same
        # scalar depth and A is an unrelated constant coverage channel.
        value_channels = depth[..., :min(depth.shape[2], 3)]
        if not np.allclose(value_channels, value_channels[..., :1], equal_nan=True):
            raise ValueError(f"Depth image has unequal channels: {path}")
        depth = depth[..., 0]
    depth = depth.astype(np.float32) * prior.scale + prior.shift
    invalid = ~np.isfinite(depth)
    valid_min = getattr(prior, "valid_min", None)
    valid_max = getattr(prior, "valid_max", None)
    if valid_min is not None:
        invalid |= depth < float(valid_min)
    if valid_max is not None:
        invalid |= depth > float(valid_max)
    if prior.invalid == "non_finite_or_non_positive":
        invalid |= depth <= 0
    elif prior.invalid not in ("non_finite", "none"):
        raise ValueError(f"Unsupported invalid-depth rule: {prior.invalid}")
    depth[invalid] = 0.0
    return depth


def load_asset_reference(reference, voxel_size, samples_per_voxel,
                         max_points=20_480_000, seed=42):
    """Load a canonical point-cloud or mesh reference as an Nx3 point array."""
    o3d = _import_open3d()
    if reference.reference_type == "point_cloud":
        cloud = o3d.io.read_point_cloud(str(reference.asset_path))
        points = np.asarray(cloud.points, dtype=np.float32)
        if len(points) == 0:
            raise ValueError(f"Reference point cloud is empty: {reference.asset_path}")
        return deterministic_cap(points, max_points, seed)
    if reference.reference_type == "mesh":
        mesh = o3d.io.read_triangle_mesh(str(reference.asset_path))
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            raise ValueError(f"Reference mesh is empty: {reference.asset_path}")
        return sample_mesh_surface(
            mesh, voxel_size, samples_per_voxel, max_points, seed
        )
    raise ValueError(f"Reference asset has unsupported type: {reference.reference_type}")


def depth_to_world_points(depth, intrinsic, world_to_camera, mask=None, stride=1):
    """Back-project camera z-depth into world coordinates."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth must be HxW, got {depth.shape}")
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    world_to_camera = np.asarray(world_to_camera, dtype=np.float64)
    if intrinsic.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError("intrinsic and world_to_camera must be 3x3 and 4x4")
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    yy, xx = np.nonzero(valid)
    if stride > 1:
        keep = (yy % stride == 0) & (xx % stride == 0)
        yy, xx = yy[keep], xx[keep]
    z = depth[yy, xx].astype(np.float64)
    x = (xx - intrinsic[0, 2]) * z / intrinsic[0, 0]
    y = (yy - intrinsic[1, 2]) * z / intrinsic[1, 1]
    camera_points = np.column_stack((x, y, z, np.ones_like(z)))
    camera_to_world = np.linalg.inv(world_to_camera)
    return (camera_points @ camera_to_world.T)[:, :3].astype(np.float32)


def deterministic_cap(points, max_points, seed=42):
    points = np.asarray(points)
    if max_points <= 0 or len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), size=max_points, replace=False)]


def update_priority_sample(points, priorities, new_points, max_points, rng):
    """Streaming uniform sample using independent random priorities."""
    new_points = np.asarray(new_points, dtype=np.float32)
    if len(new_points) == 0:
        return points, priorities
    new_priorities = rng.random(len(new_points), dtype=np.float32)
    points = new_points if points is None else np.concatenate((points, new_points))
    priorities = new_priorities if priorities is None else np.concatenate((priorities, new_priorities))
    if max_points > 0 and len(points) > max_points:
        keep = np.argpartition(priorities, -max_points)[-max_points:]
        points, priorities = points[keep], priorities[keep]
    return points, priorities


def fuse_tsdf(depth_records, mesh_path, voxel_size=0.05, sdf_trunc=0.2,
              depth_trunc=650.0, alpha_threshold=0.5):
    o3d = _import_open3d()
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size),
        sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )
    integrated = 0
    for record in depth_records:
        with np.load(record["path"]) as cache:
            depth = cache["depth"].astype(np.float32)
            alpha = cache["alpha"].astype(np.float32)
        depth[(~np.isfinite(depth)) | (depth <= 0) | (alpha < alpha_threshold)] = 0
        color = np.zeros((*depth.shape, 3), dtype=np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color), o3d.geometry.Image(depth),
            depth_scale=1.0, depth_trunc=float(depth_trunc),
            convert_rgb_to_intensity=False,
        )
        k = np.asarray(record["intrinsic"], dtype=np.float64)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            depth.shape[1], depth.shape[0], k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        )
        volume.integrate(rgbd, intrinsic, np.asarray(record["world_to_camera"], dtype=np.float64))
        integrated += 1
    if integrated == 0:
        raise ValueError("No depth maps were available for TSDF integration")
    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError("TSDF integration produced an empty mesh")
    mesh.compute_vertex_normals()
    mesh_path = Path(mesh_path)
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(mesh_path), mesh, write_ascii=False):
        raise OSError(f"Failed to write mesh: {mesh_path}")
    return mesh


def post_process_mesh(mesh, clusters_to_keep=1000, min_triangles=50):
    """Remove small disconnected TSDF components, following CityGaussianV2."""
    import copy

    if clusters_to_keep <= 0 or min_triangles < 0:
        raise ValueError("Mesh cluster limits must be non-negative")
    processed = copy.deepcopy(mesh)
    triangle_clusters, cluster_sizes, _ = processed.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters, dtype=np.int64)
    cluster_sizes = np.asarray(cluster_sizes, dtype=np.int64)
    if len(cluster_sizes) == 0:
        raise ValueError("Cannot post-process a mesh without triangle clusters")
    keep_count = min(int(clusters_to_keep), len(cluster_sizes))
    rank_threshold = np.sort(cluster_sizes)[-keep_count]
    size_threshold = max(int(rank_threshold), int(min_triangles))
    processed.remove_triangles_by_mask(cluster_sizes[triangle_clusters] < size_threshold)
    processed.remove_unreferenced_vertices()
    processed.remove_degenerate_triangles()
    if len(processed.vertices) == 0 or len(processed.triangles) == 0:
        raise ValueError("Mesh post-processing removed all geometry")
    processed.compute_vertex_normals()
    return processed


def sample_mesh_surface(mesh, voxel_size, samples_per_voxel,
                        max_points=20_480_000, seed=42,
                        chunk_size=1_000_000):
    """Uniformly sample a mesh at a tessellation-independent area density."""
    voxel_size = float(voxel_size)
    samples_per_voxel = float(samples_per_voxel)
    if voxel_size <= 0 or not np.isfinite(voxel_size):
        raise ValueError("Mesh sampling voxel_size must be finite and positive")
    if samples_per_voxel <= 0 or not np.isfinite(samples_per_voxel):
        raise ValueError("samples_per_voxel must be finite and positive")
    if chunk_size <= 0:
        raise ValueError("Mesh sampling chunk_size must be positive")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Cannot sample an empty mesh")
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    valid = np.isfinite(area) & (area > 0)
    if not np.any(valid):
        raise ValueError("Mesh has no finite, non-degenerate faces")
    faces, area = faces[valid], area[valid]
    total_area = float(area.sum())
    if not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("Mesh has invalid total surface area")
    count = max(1, int(np.ceil(total_area * samples_per_voxel / (voxel_size ** 2))))
    if max_points > 0:
        count = min(count, int(max_points))

    rng = np.random.default_rng(seed)
    probability = area / total_area
    points = np.empty((count, 3), dtype=np.float32)
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        chosen = rng.choice(len(faces), size=end - start, replace=True, p=probability)
        selected = vertices[faces[chosen]]
        uv = rng.random((end - start, 2))
        root = np.sqrt(uv[:, :1])
        chunk = (
            (1 - root) * selected[:, 0]
            + root * (1 - uv[:, 1:2]) * selected[:, 1]
            + root * uv[:, 1:2] * selected[:, 2]
        )
        points[start:end] = chunk.astype(np.float32)
    return points


def metrics_from_distances(pred_to_gt, gt_to_pred, thresholds):
    pred_to_gt = np.asarray(pred_to_gt, dtype=np.float64)
    gt_to_pred = np.asarray(gt_to_pred, dtype=np.float64)
    if pred_to_gt.size == 0 or gt_to_pred.size == 0:
        raise ValueError("Both directed distance arrays must be non-empty")
    results = {}
    for threshold in thresholds:
        threshold = float(threshold)
        if threshold <= 0:
            raise ValueError("Thresholds must be positive")
        precision = float(np.mean(pred_to_gt < threshold))
        recall = float(np.mean(gt_to_pred < threshold))
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        results[str(threshold)] = {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return results


def evaluate_point_clouds(prediction, reference, thresholds, voxel_size,
                          alignment="none", max_points=20_480_000, seed=42):
    o3d = _import_open3d()
    prediction = deterministic_cap(np.asarray(prediction, dtype=np.float64), max_points, seed)
    reference = deterministic_cap(np.asarray(reference, dtype=np.float64), max_points, seed)
    if len(prediction) == 0 or len(reference) == 0:
        raise ValueError("Prediction and reference point clouds must be non-empty")

    margin = max(float(t) for t in thresholds)
    lower, upper = reference.min(axis=0) - margin, reference.max(axis=0) + margin
    prediction = prediction[np.all((prediction >= lower) & (prediction <= upper), axis=1)]
    if len(prediction) == 0:
        raise ValueError("Prediction is empty after the GT-derived AABB crop")

    def cloud(points):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        return pcd.voxel_down_sample(float(voxel_size))

    pred_pcd, ref_pcd = cloud(prediction), cloud(reference)
    transform = np.eye(4)
    if alignment == "icp":
        transform = np.asarray(o3d.pipelines.registration.registration_icp(
            pred_pcd, ref_pcd, max(float(min(thresholds)), float(voxel_size) * 2),
            np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        ).transformation)
        pred_pcd.transform(transform)
    elif alignment != "none":
        raise ValueError(f"Unsupported alignment mode: {alignment}")

    pred_to_gt = np.asarray(pred_pcd.compute_point_cloud_distance(ref_pcd))
    gt_to_pred = np.asarray(ref_pcd.compute_point_cloud_distance(pred_pcd))
    return {
        "metrics": metrics_from_distances(pred_to_gt, gt_to_pred, thresholds),
        "prediction_points": len(pred_pcd.points),
        "reference_points": len(ref_pcd.points),
        "roi_aabb": {"min": lower.tolist(), "max": upper.tolist()},
        "alignment": alignment,
        "alignment_transform": transform.tolist(),
        "distance_summary": {
            "prediction_to_reference_mean": float(pred_to_gt.mean()),
            "reference_to_prediction_mean": float(gt_to_pred.mean()),
        },
    }


def write_point_cloud(path, points):
    o3d = _import_open3d()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(path), pcd, write_ascii=False):
        raise OSError(f"Failed to write point cloud: {path}")
