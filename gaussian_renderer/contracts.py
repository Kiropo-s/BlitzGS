from dataclasses import dataclass
from typing import Any, Optional, Sequence


@dataclass
class PreprocessResult:
    locally_preprocessed_mean2d: Sequence[Any]
    locally_preprocessed_visibility: Sequence[Any]
    locally_preprocessed_radii: Sequence[Any]
    locally_opacity: Sequence[Any]
    locally_offset_mask: Sequence[Any]
    locally_voxel_mask: Sequence[Any]
    lod_masks: Sequence[Any]
    rasterizers: Sequence[Any]
    cuda_args: Sequence[Any]
    cuda_args_test: Optional[Sequence[Any]]
    means2d: Sequence[Any]
    rgb: Sequence[Any]
    conic_opacity: Sequence[Any]
    radii: Sequence[Any]
    depths: Sequence[Any]
    means3d: Sequence[Any]
    scales: Sequence[Any]
    rotations: Sequence[Any]
    nearest_means2d: Optional[Sequence[Any]]
    nearest_rgb: Optional[Sequence[Any]]
    nearest_conic_opacity: Optional[Sequence[Any]]
    nearest_radii: Optional[Sequence[Any]]
    nearest_depths: Optional[Sequence[Any]]
    nearest_means3d: Optional[Sequence[Any]]
    nearest_scales: Optional[Sequence[Any]]
    nearest_rotations: Optional[Sequence[Any]]
    nearest_rasterizers: Optional[Sequence[Any]]
    transfer_sizes: Any
    send_indices: Any
    summed_visibility: Any = None


@dataclass
class RenderCameraResult:
    viewspace_points: Any = None
    viewspace_points_abs: Any = None
    visibility_filter: Any = None
    radii: Any = None
    observation: Any = None
    rendered_normal: Any = None
    plane_depth: Any = None
    rendered_distance: Any = None
    depth_normal: Any = None
    redistributed_scales: Any = None
    rendered_alpha: Any = None


@dataclass
class RenderResult:
    rendered_images: Sequence[Any]
    computed_locally: Sequence[Any]
    all_maps: Sequence[Any]
    observations: Sequence[Any]
    plane_depths: Sequence[Any]
    cameras: Sequence[RenderCameraResult]
    nearest_cameras: Sequence[Any]
