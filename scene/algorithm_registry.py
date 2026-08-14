from utils.registry import AlgorithmRegistry
from scene.culling import intersection_preserving, intersection_sampling
from scene.distribution import GRADIENT_SYNC_ALGORITHMS, REDISTRIBUTION_ALGORITHMS


CULLING_ALGORITHMS = AlgorithmRegistry("culling")
CULLING_ALGORITHMS.register("intersection_sampling", intersection_sampling)
CULLING_ALGORITHMS.register("intersection_preserving", intersection_preserving)
