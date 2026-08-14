import torch

from training.contracts import CameraBatch


def sample_camera_batch(train_dataset, args, context) -> CameraBatch:
    """Sample cameras using the historical local or global sampling policy."""
    if not args.local_sampling:
        cameras, nearest = train_dataset.get_batched_cameras(args.bsz)
        return CameraBatch(cameras, nearest)

    distributed = context.distributed
    assert args.bsz % distributed.world_size == 0
    local_indices = train_dataset.get_batched_cameras_idx(
        args.bsz // distributed.world_size
    )
    gathered_indices = torch.zeros(
        (distributed.world_size, len(local_indices)), device="cuda", dtype=int
    )
    local_indices = torch.tensor(local_indices, device="cuda", dtype=int)
    torch.distributed.all_gather_into_tensor(
        gathered_indices, local_indices, group=distributed.default_group
    )
    gathered_indices = gathered_indices.cpu().numpy().reshape(-1)
    cameras = train_dataset.get_batched_cameras_from_idx(gathered_indices)
    return CameraBatch(cameras, train_dataset.get_nearest_cameras(cameras))
