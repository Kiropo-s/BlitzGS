import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_func

from utils.graphics_utils import normal_from_depth_image
from utils.loss_utils import get_img_grad_weight
from utils.registry import AlgorithmRegistry



def compute_flattening_loss(gaussians, opt_args, batch_size, context):
    """Apply the existing minimum-axis prior once per Gaussian shard."""
    scales = gaussians.get_scaling
    if opt_args.scale_loss_weight <= 0:
        zero = scales.sum() * 0.0
        return zero, zero.detach(), zero.detach()

    sorted_scales = torch.sort(scales, dim=-1).values
    min_scales = sorted_scales[:, 0]

    global_count = torch.tensor(
        min_scales.numel(), dtype=torch.long, device=min_scales.device
    )
    if context.distributed.world_size > 1:
        dist.all_reduce(
            global_count, op=dist.ReduceOp.SUM,
            group=context.distributed.default_group,
        )

    global_count = global_count.clamp_min(1).to(min_scales.dtype)
    loss = opt_args.scale_loss_weight * batch_size * min_scales.sum() / global_count
    if min_scales.numel() == 0:
        zero = loss.detach()
        return loss, zero, zero

    local_flat_ratio = (
        min_scales / sorted_scales[:, 1].clamp_min(1e-8)
    ).mean()
    return loss, min_scales.mean().detach(), local_flat_ratio.detach()


def _camera_coverage(strategy, context):
    rank = context.distributed.global_rank
    if rank not in strategy.gpu_ids:
        return None
    local_rank = strategy.gpu_ids.index(rank)
    y_min = strategy.division_pos[local_rank] * context.image_layout.block_y
    y_max = min(
        strategy.division_pos[local_rank + 1] * context.image_layout.block_y,
        context.image_layout.height,
    )
    return y_min, y_max


def _geometry_map(value, channels, camera):
    height, width = int(camera.image_height), int(camera.image_width)
    if isinstance(value, torch.Tensor):
        return value
    return torch.zeros(
        (channels, height, width),
        dtype=torch.float32,
        device=camera.world_view_transform.device,
    )


def _normal_from_depth(camera, depth):
    intrinsic, extrinsic = camera.get_calib_matrix_nerf()
    normal = normal_from_depth_image(
        depth.squeeze(0),
        intrinsic.to(depth.device),
        extrinsic.to(depth.device),
    )
    return normal.permute(2, 0, 1)


def _full_ground_truth(camera, coverage, context):
    height, width = int(camera.image_height), int(camera.image_width)
    full_image = torch.zeros(
        (3, height, width),
        dtype=torch.float32,
        device=camera.world_view_transform.device,
    )
    if coverage is not None:
        y_min, y_max = coverage
        local_image = torch.clamp(camera.original_image / 255.0, 0.0, 1.0)
        if local_image.shape[1] != y_max - y_min:
            raise RuntimeError(
                "Camera image shard does not match its workload coverage: "
                f"image rows={local_image.shape[1]}, coverage=({y_min}, {y_max})"
            )
        full_image[:, y_min:y_max] = local_image
    group = context.distributed.default_group
    if context.distributed.world_size > 1:
        dist.all_reduce(full_image, op=dist.ReduceOp.SUM, group=group)
    return full_image


def _local_ground_truth(camera, coverage):
    height, width = int(camera.image_height), int(camera.image_width)
    full_image = torch.zeros(
        (3, height, width),
        dtype=torch.float32,
        device=camera.world_view_transform.device,
    )
    if coverage is None:
        return full_image
    y_min, y_max = coverage
    full_image[:, y_min:y_max] = torch.clamp(
        camera.original_image / 255.0, 0.0, 1.0
    )
    return full_image


def _owned_pixels(camera, coverage):
    height, width = int(camera.image_height), int(camera.image_width)
    mask = torch.zeros(
        (height, width), dtype=torch.bool, device=camera.world_view_transform.device
    )
    if coverage is not None:
        mask[coverage[0] : coverage[1]] = True
    return mask


def _owned_geometry_map(value, coverage):
    """Keep only the rows owned by this rank while preserving autograd."""
    if coverage is None:
        return value * 0.0
    row_mask = torch.zeros(
        (1, value.shape[-2], 1), dtype=torch.bool, device=value.device
    )
    row_mask[..., coverage[0] : coverage[1], :] = True
    return torch.where(row_mask, value, torch.zeros_like(value))


def _global_depth_strategy(camera, render_pkg, strategy, context):
    coverage = _camera_coverage(strategy, context)
    depth = _geometry_map(render_pkg.plane_depth, 1, camera)
    if context.distributed.world_size > 1:
        # Each rank renders a full image from the Gaussians overlapping its row
        # shard. Discard overlap outside the owned rows before summing shards.
        depth = _owned_geometry_map(depth, coverage)
        depth = dist_func.all_reduce(
            depth, op=dist.ReduceOp.SUM, group=context.distributed.default_group
        )
    gt_image = _full_ground_truth(camera, coverage, context)
    return _normal_from_depth(camera, depth), gt_image, _owned_pixels(camera, coverage)


def _local_depth_strategy(camera, render_pkg, strategy, context):
    coverage = _camera_coverage(strategy, context)
    depth = _geometry_map(render_pkg.plane_depth, 1, camera)
    valid = _owned_pixels(camera, coverage)
    if coverage is not None:
        y_min, y_max = coverage
        if y_min > 0:
            valid[y_min] = False
        if y_max < int(camera.image_height):
            valid[y_max - 1] = False
    return _normal_from_depth(camera, depth), _local_ground_truth(camera, coverage), valid


SINGLE_VIEW_NORMAL_STRATEGIES = AlgorithmRegistry("single-view normal strategy")
SINGLE_VIEW_NORMAL_STRATEGIES.register("global_depth", _global_depth_strategy)
SINGLE_VIEW_NORMAL_STRATEGIES.register("local_depth", _local_depth_strategy)


def compute_single_view_normal_loss(
    camera, render_pkg, strategy, opt_args, context
):
    """Compute PGSR's depth-normal/render-normal consistency loss."""
    implementation = SINGLE_VIEW_NORMAL_STRATEGIES.get(
        opt_args.single_view_normal_strategy
    )
    depth_normal, gt_image, valid = implementation(
        camera, render_pkg, strategy, context
    )
    rendered_normal = _geometry_map(render_pkg.rendered_normal, 3, camera)
    rendered_alpha = _geometry_map(render_pkg.rendered_alpha, 1, camera)
    depth_normal = depth_normal * rendered_alpha.detach()
    render_pkg.depth_normal = depth_normal

    if opt_args.wo_image_weight:
        image_weight = torch.ones_like(valid, dtype=depth_normal.dtype)
    else:
        image_weight = (1.0 - get_img_grad_weight(gt_image)).clamp(0.0, 1.0).square()
    pixel_loss = torch.abs(depth_normal - rendered_normal).sum(dim=0)
    normal_loss = (pixel_loss * image_weight * valid).sum()
    normal_loss = normal_loss / (int(camera.image_height) * int(camera.image_width))
    return opt_args.single_view_weight * normal_loss
