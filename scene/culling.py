import numpy as np
import torch

from utils.registry import AlgorithmRegistry


IMPORTANCE_METRICS = AlgorithmRegistry("importance metric")


def init_cdf_mask(importance, thres=1.0):
    importance = importance.flatten()
    if thres == 1.0:
        return torch.ones_like(importance, dtype=torch.bool)
    values, _ = torch.sort(importance + 1e-6)
    cumulative = torch.cumsum(values, dim=0)
    split_index = ((cumulative / values.sum()) > (1 - thres)).nonzero().min()
    return importance > values[split_index]


def outdoor_importance(score, accum_weights, area_proj, area_max):
    mask = area_max != 0
    updated = score + accum_weights / area_proj
    score[mask] = updated[mask]
    return score


def indoor_importance(score, accum_weights, _area_proj, _area_max):
    return score + accum_weights


IMPORTANCE_METRICS.register("outdoor", outdoor_importance)
IMPORTANCE_METRICS.register("indoor", indoor_importance)


def _collect_importance(request):
    model = request.model
    config = request.config
    views = request.scene.getTrainCameras().copy()
    score = torch.zeros(model._xyz.shape[0], device="cuda")
    accumulated_area = torch.zeros_like(score)
    model._alloc_culling(model._xyz.shape[0], len(views))
    count_radii = torch.zeros((model._xyz.shape[0], 1), device="cuda")
    count_visible = torch.zeros_like(count_radii)
    metric = IMPORTANCE_METRICS.get(getattr(config, "imp_metric", "outdoor"))

    for view in views:
        rendered = request.renderer(
            view,
            model,
            request.pipeline,
            request.background,
            culling=model._get_culling_view(view.uid),
        )
        weights = rendered["accum_weights"]
        area_proj = rendered["area_proj"]
        area_max = rendered["area_max"]
        accumulated_area += area_max
        score = metric(score, weights, area_proj, area_max)
        non_prune = init_cdf_mask(importance=weights, thres=0.99)
        model._set_culling_view(view.uid, ~non_prune)
        count_radii[rendered["radii"] > 0] += 1
        count_visible[non_prune] += 1

    score[accumulated_area == 0] = 0
    return score, count_radii, count_visible


def intersection_preserving(request):
    model = request.model
    config = request.config
    score, count_radii, count_visible = _collect_importance(request)
    prune = ~init_cdf_mask(importance=score, thres=0.99)
    model.factor_culling = count_visible / (count_radii + 1e-1)
    if getattr(config, "count_vis_prune", False):
        prune = torch.logical_or(prune, (count_visible <= 1)[:, 0])
    if not getattr(config, "disable_simp2_prune", False):
        model.prune_points(prune)


def intersection_sampling(request):
    model = request.model
    config = request.config
    score, count_radii, count_visible = _collect_importance(request)
    probabilities = (score / score.sum()).cpu().numpy()
    count = model._xyz.shape[0]
    nonzero = int((probabilities != 0).sum())
    sample_count = min(int(count * getattr(config, "sampling_factor", 0.8)), nonzero)
    indices = np.random.choice(
        count, size=sample_count, p=probabilities, replace=False
    )
    keep = np.zeros(count, dtype=bool)
    keep[indices] = True
    model.factor_culling = count_visible / (count_radii + 1e-1)
    prune = torch.tensor(~keep, device="cuda")
    if getattr(config, "count_vis_prune", False):
        prune = torch.logical_or(prune, (count_visible <= 1)[:, 0])
    if not getattr(config, "disable_simp1_prune", False):
        model.prune_points(prune)
