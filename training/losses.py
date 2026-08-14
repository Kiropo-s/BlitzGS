import torch
import torch.distributed as dist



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
