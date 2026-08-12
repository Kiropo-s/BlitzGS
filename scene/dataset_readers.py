from typing import NamedTuple

import numpy as np
from plyfile import PlyData, PlyElement

from scene.gaussian_model import BasicPointCloud


class CameraInfo(NamedTuple):
    uid: int
    R: np.ndarray
    T: np.ndarray
    FovY: float
    FovX: float
    image: np.ndarray | None
    image_path: str
    image_name: str
    depth_params: dict | None
    width: int
    height: int


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud | None
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def storePly(path, xyz, rgb):
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    normals = np.zeros_like(xyz)
    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements[:] = list(map(tuple, np.concatenate((xyz, normals, rgb), axis=1)))
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)
