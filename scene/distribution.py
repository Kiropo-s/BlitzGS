import torch
import torch.distributed as dist

from utils.registry import AlgorithmRegistry


def _sparse_ids(tensors):
    rows = [torch.nonzero(tensor)[:, 0] for tensor in tensors]
    return torch.unique(torch.cat(rows), sorted=True)


def sparse_gradient_sync(model, group):
    with torch.no_grad():
        sparse_mask = torch.zeros(model._xyz.shape[0], dtype=torch.bool, device="cuda")
        sparse_mask[_sparse_ids([model._xyz.grad.data])] = True
        torch.distributed.all_reduce(sparse_mask, op=dist.ReduceOp.SUM, group=group)
        for parameter in model.all_parameters():
            gradients = parameter.grad.data[sparse_mask].contiguous()
            torch.distributed.all_reduce(gradients, op=dist.ReduceOp.SUM, group=group)
            parameter.grad.data[sparse_mask] = gradients

    context = model.context
    if context.logger:
        nonzero = sparse_mask.sum().item()
        total = sparse_mask.shape[0]
        context.logger.write(
            "iterations:[{}, {}) non_zero_indices_cnt: {} "
            "total_indices_cnt: {} ratio: {}\n".format(
                context.iteration, context.iteration + context.args.bsz,
                nonzero, total, nonzero / total,
            )
        )


def dense_gradient_sync(model, group):
    with torch.no_grad():
        for parameter in model.all_parameters():
            torch.distributed.all_reduce(
                parameter.grad.data, op=dist.ReduceOp.SUM, group=group
            )


def fused_dense_gradient_sync(model, group):
    with torch.no_grad():
        gradients = [parameter.grad.data for parameter in model.all_parameters()]
        shapes = [gradient.shape for gradient in gradients]
        flattened = [gradient.reshape(gradient.shape[0], -1) for gradient in gradients]
        widths = [gradient.shape[1] for gradient in flattened]
        fused = torch.cat(flattened, dim=1).contiguous()
        torch.distributed.all_reduce(fused, op=dist.ReduceOp.SUM, group=group)
        for gradient, shape, synced in zip(
            gradients, shapes, torch.split(fused, widths, dim=1)
        ):
            gradient.copy_(synced.reshape(shape))


def fused_sparse_gradient_sync(model, group):
    with torch.no_grad():
        parameters = list(model.all_parameters())
        sparse_mask = torch.zeros(model._xyz.shape[0], dtype=torch.bool, device="cuda")
        sparse_mask[_sparse_ids([model._xyz.grad.data])] = True
        torch.distributed.all_reduce(sparse_mask, op=dist.ReduceOp.SUM, group=group)
        shapes = [parameter.grad.data[sparse_mask].shape for parameter in parameters]
        selected_count = int(sparse_mask.sum().item())
        selected = [
            parameter.grad.data[sparse_mask].reshape(selected_count, -1)
            for parameter in parameters
        ]
        widths = [gradient.shape[1] for gradient in selected]
        fused = torch.cat(
            selected, dim=1
        ).contiguous()
        torch.distributed.all_reduce(fused, op=dist.ReduceOp.SUM, group=group)
        for parameter, shape, synced in zip(
            parameters, shapes, torch.split(fused, widths, dim=1)
        ):
            parameter.grad.data[sparse_mask] = synced.reshape(shape)


GRADIENT_SYNC_ALGORITHMS = AlgorithmRegistry("gradient sync")
GRADIENT_SYNC_ALGORITHMS.register("dense", dense_gradient_sync)
GRADIENT_SYNC_ALGORITHMS.register("sparse", sparse_gradient_sync)
GRADIENT_SYNC_ALGORITHMS.register("fused_dense", fused_dense_gradient_sync)
GRADIENT_SYNC_ALGORITHMS.register("fused_sparse", fused_sparse_gradient_sync)


def no_redistribute(_model):
    return None


def random_redistribute(model):
    return model._redistribute_randomly()


REDISTRIBUTION_ALGORITHMS = AlgorithmRegistry("redistribution")
REDISTRIBUTION_ALGORITHMS.register("no_redistribute", no_redistribute)
REDISTRIBUTION_ALGORITHMS.register("random_redistribute", random_redistribute)
