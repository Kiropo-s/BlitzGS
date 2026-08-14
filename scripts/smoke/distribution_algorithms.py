#!/usr/bin/env python3

import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scene.distribution import GRADIENT_SYNC_ALGORITHMS
from utils.runtime_context import DistributedContext, RuntimeContext


class _Model:
    def __init__(self, context):
        self.context = context
        self._xyz = torch.nn.Parameter(torch.zeros((3, 3), device="cuda"))
        self._features_dc = torch.nn.Parameter(torch.zeros((3, 1, 3), device="cuda"))
        self._features_rest = torch.nn.Parameter(torch.zeros((3, 2, 3), device="cuda"))
        self._opacity = torch.nn.Parameter(torch.zeros((3, 1), device="cuda"))
        self._scaling = torch.nn.Parameter(torch.zeros((3, 3), device="cuda"))
        self._rotation = torch.nn.Parameter(torch.zeros((3, 4), device="cuda"))

    def all_parameters(self):
        return iter((
            self._xyz, self._features_dc, self._features_rest,
            self._opacity, self._scaling, self._rotation,
        ))


def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    context = RuntimeContext(distributed=DistributedContext(
        rank, local_rank, world_size, dist.group.WORLD, dist.group.WORLD
    ))
    model = _Model(context)

    for name in GRADIENT_SYNC_ALGORITHMS.names():
        for parameter in model.all_parameters():
            parameter.grad = torch.zeros_like(parameter)
            parameter.grad[rank] = rank + 1.0
        GRADIENT_SYNC_ALGORITHMS.get(name)(model, dist.group.WORLD)
        for parameter in model.all_parameters():
            expected = torch.zeros_like(parameter)
            for source_rank in range(world_size):
                expected[source_rank] = source_rank + 1.0
            if not torch.equal(parameter.grad, expected):
                raise AssertionError(f"{name} produced incorrect gradients")
        if rank == 0:
            print(f"{name}: ok")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
