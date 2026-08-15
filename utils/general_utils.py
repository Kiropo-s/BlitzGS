#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from torch import nn
import sys
from datetime import datetime
import numpy as np
import random
import os
import torch.distributed as dist
import time
from argparse import Namespace
import psutil
from utils.runtime_context import DistributedContext, RuntimeContext
from utils.config_io import write_config

def should_store_camera_image(uid, args, context):
    """Return whether the current rank owns the image data for a camera."""
    if getattr(args, "skip_camera_images", False):
        return False
    if not args.distributed_dataset_storage:
        return True
    if args.local_sampling:
        return context.distributed.global_rank == uid % context.distributed.world_size
    return context.distributed.local_rank == 0


def check_update_at_this_iter(iteration, bsz, update_interval, update_residual):
    residual_l = iteration % update_interval
    residual_r = residual_l + bsz
    # residual_l <= update_residual < residual_r
    if residual_l <= update_residual and update_residual < residual_r:
        return True
    # residual_l <= update_residual+update_interval < residual_r
    if (
        residual_l <= update_residual + update_interval
        and update_residual + update_interval < residual_r
    ):
        return True
    return False


class SingleGPUGroup:
    def __init__(self):
        pass

    def rank(self):
        return 0

    def size(self):
        return 1


def check_comm_group(context):
    distributed = context.distributed
    tensor = torch.ones(1, device="cuda")
    if distributed.world_size > 1:
        torch.distributed.all_reduce(tensor, group=distributed.default_group)
        print(
            f"DEFAULT_GROUP.rank() {distributed.default_group.rank()} tensor: {tensor.item()}\n",
            flush=True,
        )
def init_distributed(args):
    distributed = DistributedContext(
        global_rank=int(os.environ.get("RANK", 0)),
        local_rank=int(os.environ.get("LOCAL_RANK", 0)),
        world_size=int(os.environ.get("WORLD_SIZE", 1)),
    )
    if distributed.world_size > 1:
        torch.distributed.init_process_group(
            "nccl", rank=distributed.global_rank, world_size=distributed.world_size
        )
        assert torch.cuda.is_available(), "Distributed mode requires CUDA"
        assert (
            torch.distributed.is_initialized()
        ), "Distributed mode requires init_distributed() to be called first"

        distributed.default_group = dist.group.WORLD

        num_gpu_per_node = min(torch.cuda.device_count(), distributed.world_size)
        n_of_nodes = distributed.world_size // num_gpu_per_node
        all_in_node_group = []
        for rank in range(n_of_nodes):
            in_node_group_ranks = list(
                range(rank * num_gpu_per_node, (rank + 1) * num_gpu_per_node)
            )
            all_in_node_group.append(dist.new_group(in_node_group_ranks))
        node_rank = distributed.global_rank // num_gpu_per_node
        distributed.in_node_group = all_in_node_group[node_rank]
        print(
            "Initializing -> "
            + " world_size: "
            + str(distributed.world_size)
            + " rank: "
            + str(distributed.default_group.rank())
            + "     in_node_size: "
            + str(distributed.in_node_group.size())
            + " in_node_rank: "
            + str(distributed.in_node_group.rank())
        )

    else:
        distributed.default_group = SingleGPUGroup()
        distributed.in_node_group = SingleGPUGroup()
    return RuntimeContext(args=args, distributed=distributed)


def our_allgather_among_cpu_processes_float_list(data, group):
    ## official implementation: torch.distributed.all_gather_object()
    # all_data = [None for _ in range(group.size())]
    # torch.distributed.all_gather_object(all_data, data, group=group)

    ## my hand-written allgather.
    # data should a list of floats
    assert isinstance(data, list) and isinstance(
        data[0], float
    ), "data should be a list of float"
    data_gpu = torch.tensor(data, dtype=torch.float32, device="cuda")
    all_data_gpu = torch.empty(
        (group.size(), len(data_gpu)), dtype=torch.float32, device="cuda"
    )
    if group.size() > 1:
        torch.distributed.all_gather_into_tensor(all_data_gpu, data_gpu, group=group)
    else:
        all_data_gpu = data_gpu.unsqueeze(0)

    all_data = all_data_gpu.cpu().tolist()
    return all_data


def get_local_chunk_l_r(array_length, world_size, rank):
    chunk_size = (array_length + world_size - 1) // world_size
    l = rank * chunk_size
    r = min(l + chunk_size, array_length)
    return l, r


def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


def check_initial_gpu_memory_usage(prefix, context):
    if context.iteration not in [0, 1]:
        return
    args = context.args
    log_file = context.logger
    if (
        hasattr(args, "check_gpu_memory")
        and args.check_gpu_memory
        and log_file is not None
    ):
        log_file.write(
            "check_gpu_memory["
            + prefix
            + "]: Memory usage: {} GB. Max Memory usage: {} GB.\n".format(
                torch.cuda.memory_allocated() / 1024 / 1024 / 1024,
                torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024,
            )
        )






def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    Copied from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    :param conf: config subtree 'lr' or similar
    :param max_steps: int, the number of steps during optimization.
    :return HoF which takes step as input
    """

    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp
    return helper





def check_memory_usage(log_file, args, iteration, gaussians, before_densification_stop, context):

    memory_usage = torch.cuda.memory_allocated() / 1024 / 1024 / 1024
    max_memory_usage = torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024
    max_reserved_memory = torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024
    now_reserved_memory = torch.cuda.memory_reserved() / 1024 / 1024 / 1024
    log_str = ""
    log_str += "iteration[{},{}) {}Now num of 3dgs: {}. Now Memory usage: {} GB. Max Memory usage: {} GB. Max Reserved Memory: {} GB. Now Reserved Memory: {} GB. \n".format(
        iteration,
        iteration + args.bsz,
        "densify_and_prune. " if not before_densification_stop else "",
        gaussians.get_xyz.shape[0],
        memory_usage,
        max_memory_usage,
        max_reserved_memory,
        now_reserved_memory,
    )
    if args.log_memory_summary:
        log_str += "Memory Summary: {} GB \n".format(torch.cuda.memory_summary())

    if args.check_gpu_memory:
        log_file.write(log_str)

    if before_densification_stop:
        memory_usage_list = our_allgather_among_cpu_processes_float_list(
            [memory_usage], context.distributed.default_group
        )
        # print("total memory: ", torch.cuda.get_device_properties(0).total_memory)
        total_memory = (
            torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024
        )
        if (
            max([a[0] for a in memory_usage_list])
            > args.densify_memory_limit_percentage * total_memory
        ):  # If memory usage is reaching the upper bound of GPU memory, stop densification to avoid OOM by fragmentation and etc.
            # print(
            #     "Reserved Memory usage is reaching the upper bound of GPU memory. stop densification.\n"
            # )
            log_file.write(
                "stop densification.\n"
            )
            args.disable_auto_densification = True


def PILtoTorch(pil_image, resolution, args, log_file, decompressed_image=None):
    if decompressed_image is not None:
        return decompressed_image
    pil_image.load()
    resized_image_PIL = pil_image.resize(resolution)
    if args.time_image_loading:
        start_time = time.time()
    resized_image = torch.from_numpy(np.array(resized_image_PIL))
    if args.time_image_loading:
        log_file.write(f"pil->numpy->torch in {time.time() - start_time} seconds\n")
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)




def PILtoTorch_1(pil_image, resolution=None):
    if resolution is None:
        resized_image_PIL = pil_image
    else:
        resized_image_PIL = pil_image.resize(resolution)
    resized_image = torch.from_numpy(np.array(resized_image_PIL)) / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)





def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    Copied from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    :param conf: config subtree 'lr' or similar
    :param max_steps: int, the number of steps during optimization.
    :return HoF which takes step as input
    """

    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper


def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty


def strip_symmetric(sym):
    return strip_lowerdiag(sym)


def build_rotation(r):
    norm = torch.sqrt(
        r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1] + r[:, 2] * r[:, 2] + r[:, 3] * r[:, 3]
    )

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device="cuda")

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]

    L = R @ L
    return L


def safe_state(silent, context):
    old_f = sys.stdout

    class F:
        def __init__(self, silent):
            self.silent = silent

        def write(self, x):
            if not self.silent:
                if x.endswith("\n"):
                    old_f.write(
                        x.replace(
                            "\n",
                            " [{}]\n".format(
                                str(datetime.now().strftime("%d/%m %H:%M:%S"))
                            ),
                        )
                    )
                else:
                    old_f.write(x)

        def flush(self):
            old_f.flush()

    sys.stdout = F(silent)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(context.device)


def prepare_output_and_logger(args, context):
    # Set up output folder
    if context.distributed.global_rank != 0:
        return
    context.print_rank_0("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    write_config(args.model_path, args)


def log_cpu_memory_usage(position_str, context):
    args = context.args
    if not args.check_cpu_memory:
        return
    context.logger.write(
        "[Check CPU Memory]"
        + position_str
        + " ->  Memory Usage: {} GB. Available Memory: {} GB. Total memory: {} GB\n".format(
            psutil.virtual_memory().used / 1024 / 1024 / 1024,
            psutil.virtual_memory().available / 1024 / 1024 / 1024,
            psutil.virtual_memory().total / 1024 / 1024 / 1024,
        )
    )


def merge_multiple_checkpoints(checkpoint_files, context):
    all_model_params = []
    start_from_this_iteration = 0
    for checkpoint_file in checkpoint_files:
        (model_params, start_from_this_iteration) = torch.load(
            checkpoint_file, map_location=context.device
        )
        all_model_params.append(model_params)

    active_sh_degree = all_model_params[0][0]

    xyz = torch.cat([model_params[1] for model_params in all_model_params], dim=0)
    features_dc = torch.cat(
        [model_params[2] for model_params in all_model_params], dim=0
    )
    features_rest = torch.cat(
        [model_params[3] for model_params in all_model_params], dim=0
    )
    scaling = torch.cat([model_params[4] for model_params in all_model_params], dim=0)
    rotation = torch.cat([model_params[5] for model_params in all_model_params], dim=0)
    opacity = torch.cat([model_params[6] for model_params in all_model_params], dim=0)
    max_radii2D = torch.cat(
        [model_params[7] for model_params in all_model_params], dim=0
    )
    xyz_gradient_accum = torch.cat(
        [model_params[8] for model_params in all_model_params], dim=0
    )
    denom = torch.cat([model_params[9] for model_params in all_model_params], dim=0)
    opt_dict = None
    spatial_lr_scale = all_model_params[0][-1]

    merged_model_params = (
        active_sh_degree,
        nn.Parameter(xyz.requires_grad_(True)),
        nn.Parameter(features_dc.requires_grad_(True)),
        nn.Parameter(features_rest.requires_grad_(True)),
        nn.Parameter(scaling.requires_grad_(True)),
        nn.Parameter(rotation.requires_grad_(True)),
        nn.Parameter(opacity.requires_grad_(True)),
        max_radii2D,
        xyz_gradient_accum,
        denom,
        opt_dict,
        spatial_lr_scale,
    )

    return merged_model_params, start_from_this_iteration


def get_part_of_checkpoints(checkpoint_file, num_parts, part_id, context):
    (model_params, start_from_this_iteration) = torch.load(
        checkpoint_file, map_location=context.device
    )

    num_gaussians = model_params[1].shape[0]
    num_gaussians_per_part = num_gaussians // num_parts + 1
    start_idx = part_id * num_gaussians_per_part
    end_idx = min((part_id + 1) * num_gaussians_per_part, num_gaussians)

    active_sh_degree = model_params[0]
    xyz = model_params[1][start_idx:end_idx]
    features_dc = model_params[2][start_idx:end_idx]
    features_rest = model_params[3][start_idx:end_idx]
    scaling = model_params[4][start_idx:end_idx]
    rotation = model_params[5][start_idx:end_idx]
    opacity = model_params[6][start_idx:end_idx]
    max_radii2D = model_params[7][start_idx:end_idx]
    xyz_gradient_accum = model_params[8][start_idx:end_idx]
    denom = model_params[9][start_idx:end_idx]
    opt_dict = None
    spatial_lr_scale = model_params[11]

    new_model_params = (
        active_sh_degree,
        nn.Parameter(xyz.requires_grad_(True)),
        nn.Parameter(features_dc.requires_grad_(True)),
        nn.Parameter(features_rest.requires_grad_(True)),
        nn.Parameter(scaling.requires_grad_(True)),
        nn.Parameter(rotation.requires_grad_(True)),
        nn.Parameter(opacity.requires_grad_(True)),
        max_radii2D,
        xyz_gradient_accum,
        denom,
        opt_dict,
        spatial_lr_scale,
    )
    return new_model_params, start_from_this_iteration


def drop_duplicate_gaussians(model_params, drop_duplicate_gaussians_coeff):
    if drop_duplicate_gaussians_coeff == 1.0:
        return model_params

    active_sh_degree = model_params[0]
    xyz = model_params[1]
    features_dc = model_params[2]
    features_rest = model_params[3]
    scaling = model_params[4]
    rotation = model_params[5]
    opacity = model_params[6]
    max_radii2D = model_params[7]
    xyz_gradient_accum = model_params[8]
    denom = model_params[9]
    opt_dict = None
    spatial_lr_scale = model_params[11]

    all_indices = torch.arange(
        int(xyz.shape[0] * drop_duplicate_gaussians_coeff), device=xyz.device
    )
    keep_indices = all_indices % xyz.shape[0]

    return (
        active_sh_degree,
        nn.Parameter(xyz[keep_indices].requires_grad_(True)),
        nn.Parameter(features_dc[keep_indices].requires_grad_(True)),
        nn.Parameter(features_rest[keep_indices].requires_grad_(True)),
        nn.Parameter(scaling[keep_indices].requires_grad_(True)),
        nn.Parameter(rotation[keep_indices].requires_grad_(True)),
        nn.Parameter(opacity[keep_indices].requires_grad_(True)),
        max_radii2D[keep_indices],
        xyz_gradient_accum[keep_indices],
        denom[keep_indices],
        opt_dict,
        spatial_lr_scale,
    )


def load_checkpoint(args, context):
    group = context.distributed.default_group
    number_files = len(os.listdir(args.start_checkpoint))
    if args.start_checkpoint[-1] != "/":
        args.start_checkpoint += "/"
    if number_files == group.size():
        # file_name = args.start_checkpoint+"chkpnt" + str(DEFAULT_GROUP.rank()) + ".pth"
        file_name = (
            args.start_checkpoint
            + "chkpnt_ws="
            + str(number_files)
            + "_rk="
            + str(group.rank())
            + ".pth"
        )
        (model_params, start_from_this_iteration) = torch.load(file_name)

    elif number_files > group.size():
        assert (
            number_files % group.size() == 0
        ), "The number of files in the checkpoint folder must be a multiple of the number of processes."
        local_processed_file_names = []
        for i in range(group.rank(), number_files, group.size()):
            local_processed_file_names.append(
                args.start_checkpoint
                + "chkpnt_ws="
                + str(number_files)
                + "_rk="
                + str(i)
                + ".pth"
            )
        (model_params, start_from_this_iteration) = merge_multiple_checkpoints(
            local_processed_file_names, context
        )
        file_name = local_processed_file_names
    elif number_files < group.size():
        assert (
            group.size() % number_files == 0
        ), "The number of files in the checkpoint folder must be a divisor of the number of processes."
        # file_name = args.start_checkpoint+"chkpnt" + str(DEFAULT_GROUP.rank() % number_files) + ".pth"
        file_name = (
            args.start_checkpoint
            + "chkpnt_ws="
            + str(number_files)
            + "_rk="
            + str(group.rank() % number_files)
            + ".pth"
        )
        (model_params, start_from_this_iteration) = get_part_of_checkpoints(
            file_name,
            group.size() // number_files,
            group.rank() // number_files,
            context,
        )

    if args.drop_duplicate_gaussians_coeff != 1.0:
        model_params = drop_duplicate_gaussians(
            model_params, args.drop_duplicate_gaussians_coeff
        )

    return model_params, start_from_this_iteration
