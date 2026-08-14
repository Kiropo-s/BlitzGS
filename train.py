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

import os
import torch
import sys
import json
from utils.general_utils import safe_state, init_distributed
from argparse import ArgumentParser
from arguments import (
    AuxiliaryParams,
    ModelParams,
    PipelineParams,
    OptimizationParams,
    DistributionParams,
    BenchmarkParams,
    DebugParams,
    print_all_args,
    init_args,
)
from training.engine import training
import debugpy
if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    ap = AuxiliaryParams(parser)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    dist_p = DistributionParams(parser)
    bench_p = BenchmarkParams(parser)
    debug_p = DebugParams(parser)
    args = parser.parse_args(sys.argv[1:])

    rank = int(os.environ.get("LOCAL_RANK", 0))

    context = init_distributed(args)

    ## Prepare arguments.
    # Check arguments
    init_args(args, context)

    # create log folder
    if context.distributed.global_rank == 0:
        os.makedirs(args.log_folder, exist_ok=True)
        os.makedirs(args.model_path, exist_ok=True)
    if context.distributed.world_size > 1:
        torch.distributed.barrier(
            group=context.distributed.default_group
        )  # log_folder is created before other ranks start writing log.
    if context.distributed.global_rank == 0:
        with open(args.log_folder + "/args.json", "w") as f:
            json.dump(vars(args), f)

    # Initialize system state (RNG)
    context.device = torch.device("cuda", context.distributed.local_rank)
    safe_state(args.quiet, context)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # Initialize log file and print all args
    log_file = open(
        args.log_folder
        + "/python_ws="
        + str(context.distributed.world_size)
        + "_rk="
        + str(context.distributed.global_rank)
        + ".log",
        "a" if args.auto_start_checkpoint else "w",
    )
    context.logger = log_file
    print_all_args(args, log_file, context)

    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args,
        log_file,
        context=context,
    )

    # All done
    if context.distributed.world_size > 1:
        torch.distributed.barrier(group=context.distributed.default_group)
    context.print_rank_0("\nTraining complete.")
