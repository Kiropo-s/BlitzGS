"""Training lifecycle orchestration for Gaussian algorithms."""

from dataclasses import dataclass
from typing import Any

from scene.algorithm_registry import CULLING_ALGORITHMS


@dataclass(frozen=True)
class CullingRequest:
    model: Any
    scene: Any
    renderer: Any
    iteration: int
    config: Any
    pipeline: Any
    background: Any


class GaussianLifecycle:
    def __init__(self, model):
        self.model = model

    def capture(self):
        return self.model.capture()

    def densify_and_prune(self, *args, **kwargs):
        return self.model.densify_and_prune(*args, **kwargs)

    def prune(self, mask):
        return self.model.prune_points(mask)

    def redistribute(self):
        return self.model.redistribute_gaussians()

    def cull_by_sampling(self, *args, **kwargs):
        return CULLING_ALGORITHMS.get("intersection_sampling")(
            CullingRequest(self.model, *args, **kwargs)
        )

    def cull_preserving_intersections(self, *args, **kwargs):
        return CULLING_ALGORITHMS.get("intersection_preserving")(
            CullingRequest(self.model, *args, **kwargs)
        )
