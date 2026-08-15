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
import random
import json
from random import randint
from utils.system_utils import searchForMaxIteration
from scene.canonical_reader import read_canonical_scene
from scene.dataset_readers import CameraInfo, SceneInfo, storePly
from scene.gaussian_model import GaussianModel
from scene.sampling import SceneDataset
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON, _get_resolution
import utils.general_utils as utils
import torch
import numpy as np
from utils.graphics_utils import BasicPointCloud


class _NullLogFile:
    def write(self, _msg):
        return


_NULL_LOG_FILE = _NullLogFile()


class Scene:

    gaussians: GaussianModel

    def __init__(
        self, args, gaussians: GaussianModel, context, load_iteration=None, shuffle=True,
        read_only=False, compute_nearest=True,
    ):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.context = context
        log_file = context.logger or _NULL_LOG_FILE
        

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(
                    os.path.join(self.model_path, "point_cloud")
                )
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        utils.log_cpu_memory_usage("before loading images meta data", context)
        scene_info = read_canonical_scene(
            args.source_path,
            args.split,
            args.eval,
            CameraInfo,
            SceneInfo,
        )

        if not self.loaded_iter and not read_only:
            points = self.save_ply(scene_info.point_cloud, args.ratio, os.path.join(self.model_path, "input.ply"))
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), "w") as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(
                scene_info.train_cameras
            )  # Multi-res consistent random shuffling
            random.shuffle(
                scene_info.test_cameras
            )  # Multi-res consistent random shuffling

        utils.log_cpu_memory_usage("before decoding images", context)

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        print(f'camera_extent: {self.cameras_extent}')
        # Set image size to global variable
        orig_w, orig_h = (
            scene_info.train_cameras[0].width,
            scene_info.train_cameras[0].height,
        )
        res_w, res_h = _get_resolution(orig_w, orig_h, args.resolution, context)
        context.image_layout.height = res_h
        context.image_layout.width = res_w
        # Dataset size in GB
        dataset_size_in_GB = (
            1.0
            * (len(scene_info.train_cameras) + len(scene_info.test_cameras))
            * res_w
            * res_h
            * (3)
            / 1e9
        )
        log_file.write(f"Dataset size: {dataset_size_in_GB} GB\n")
        preload_threshold = getattr(args, "preload_dataset_to_gpu_threshold", 3)
        if (
            dataset_size_in_GB < preload_threshold
            and not getattr(args, "skip_camera_images", False)
        ):  # 10GB memory limit for dataset
            log_file.write(
                f"[NOTE]: Preloading dataset({dataset_size_in_GB}GB) to GPU. Disable local_sampling and distributed_dataset_storage.\n"
            )
            print(
                f"[NOTE]: Preloading dataset({dataset_size_in_GB}GB) to GPU. Disable local_sampling and distributed_dataset_storage."
            )
            args.preload_dataset_to_gpu = True
            args.local_sampling = False
            args.distributed_dataset_storage = False

        context.print_rank_0("Decoding Training Cameras")

        self.train_cameras = None
        self.test_cameras = None
        self.multi_view_num = args.multi_view_num
        num_train_cameras = getattr(args, "num_train_cameras", -1)
        if not args.eval:
            if num_train_cameras >= 0:
                train_cameras = scene_info.train_cameras[: num_train_cameras]
            else:
                train_cameras = scene_info.train_cameras
            self.train_cameras = cameraList_from_camInfos(train_cameras, args, context)
            # output the number of cameras in the training set and image size to the log file
            log_file.write(
                "Number of local training cameras: {}\n".format(len(self.train_cameras))
            )
            if len(self.train_cameras) > 0:
                log_file.write(
                    "Image size: {}x{}\n".format(
                        self.train_cameras[0].image_height,
                        self.train_cameras[0].image_width,
                    )
                )
            

        # if args.eval:
        context.print_rank_0("Decoding Test Cameras")
        num_test_cameras = getattr(args, "num_test_cameras", -1)
        if num_test_cameras >= 0:
            test_cameras = scene_info.test_cameras[: num_test_cameras]
        else:
            test_cameras = scene_info.test_cameras
        self.test_cameras = cameraList_from_camInfos(test_cameras, args, context)
        # output the number of cameras in the training set and image size to the log file
        log_file.write(
            "Number of local test cameras: {}\n".format(len(self.test_cameras))
        )
        if len(self.test_cameras) > 0:
            log_file.write(
                "Image size: {}x{}\n".format(
                    self.test_cameras[0].image_height,
                    self.test_cameras[0].image_width,
                )
            )

        if compute_nearest:
            print("computing nearest_id")
        self.world_view_transforms = []
        camera_centers = []
        center_rays = []
        if not args.eval and compute_nearest:
            for id, cur_cam in enumerate(self.train_cameras):
                self.world_view_transforms.append(cur_cam.world_view_transform)
                camera_centers.append(cur_cam.camera_center)
                R = torch.tensor(cur_cam.R).float().cuda()
                T = torch.tensor(cur_cam.T).float().cuda()
                center_ray = torch.tensor([0.0,0.0,1.0]).float().cuda()
                center_ray = center_ray@R.transpose(-1,-2)
                center_rays.append(center_ray)
            self.world_view_transforms = torch.stack(self.world_view_transforms)
            camera_centers = torch.stack(camera_centers, dim=0)
            center_rays = torch.stack(center_rays, dim=0)
            center_rays = torch.nn.functional.normalize(center_rays, dim=-1)
            diss = torch.norm(camera_centers[:,None] - camera_centers[None], dim=-1).detach().cpu().numpy()
            tmp = torch.sum(center_rays[:,None]*center_rays[None], dim=-1)
            angles = torch.arccos(tmp)*180/3.14159
            angles = angles.detach().cpu().numpy()
            with open(os.path.join(self.model_path, "multi_view.json"), 'w') as file:
                for id, cur_cam in enumerate(self.train_cameras):
                    sorted_indices = np.lexsort((angles[id], diss[id]))
                    # sorted_indices = np.lexsort((diss[id], angles[id]))
                    mask = (angles[id][sorted_indices] < args.multi_view_max_angle) & \
                        (diss[id][sorted_indices] > args.multi_view_min_dis) & \
                        (diss[id][sorted_indices] < args.multi_view_max_dis)
                    sorted_indices = sorted_indices[mask]
                    multi_view_num = min(self.multi_view_num, len(sorted_indices))
                    json_d = {'ref_name' : cur_cam.image_name, 'nearest_name': []}
                    for index in sorted_indices[:multi_view_num]:
                        cur_cam.nearest_id.append(index)
                        cur_cam.nearest_names.append(self.train_cameras[index].image_name)
                        json_d["nearest_name"].append(self.train_cameras[index].image_name)
                    json_str = json.dumps(json_d, separators=(',', ':'))
                    file.write(json_str)
                    file.write('\n')


        utils.check_initial_gpu_memory_usage("after Loading all images", context)
        utils.log_cpu_memory_usage("after decoding images", context)

        if self.loaded_iter:
            self.gaussians.load_ply(
                os.path.join(
                    self.model_path, "point_cloud", "iteration_" + str(self.loaded_iter)
                )
            )
        elif hasattr(args, "load_ply_path"):
            self.gaussians.load_ply(args.load_ply_path)
        elif not read_only:
            self.gaussians.create_from_pcd(
                points, self.cameras_extent, cameras=self.train_cameras
            )
        else:
            raise ValueError("read_only Scene requires load_iteration or args.load_ply_path")

        utils.check_initial_gpu_memory_usage("after initializing point cloud", context)
        utils.log_cpu_memory_usage("after loading initial 3dgs points", context)

    def save(self, iteration):
        point_cloud_path = os.path.join(
            self.model_path, "point_cloud/iteration_{}".format(iteration)
        )
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def save_ply(self, pcd, ratio, path):
        points = torch.tensor(pcd.points[::ratio]).float().cuda()
        colors = torch.tensor(pcd.colors[::ratio]).float().cuda()
        storePly(path, points.cpu().numpy(), colors.cpu().numpy())
        return BasicPointCloud(
            points=points.cpu().numpy(),
            colors=colors.cpu().numpy(),
            normals=np.zeros_like(points.cpu().numpy()),
        )

    def getTrainCameras(self):
        return self.train_cameras

    def getTestCameras(self):
        return self.test_cameras

    def log_scene_info_to_file(self, log_file, prefix_str=""):
        log_file.write("scaling shape: {}\n".format(self.gaussians._scaling.shape))
        log_file.write("opacity shape: {}\n".format(self.gaussians._opacity.shape))
        log_file.write("rotation shape: {}\n".format(self.gaussians._rotation.shape))
