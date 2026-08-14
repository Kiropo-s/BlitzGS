import random

import torch

class SceneDataset:
    """Camera sampling state for a loaded scene."""

    def __init__(self, cameras, context):
        self.cameras = cameras
        self.camera_size = len(self.cameras)
        self.sample_camera_idx = [
            i
            for i, camera in enumerate(self.cameras)
            if camera.original_image_backup is not None
        ]
        self.cur_epoch_cameras = []
        self.cur_iteration = 0
        self.iteration_loss = []
        self.epoch_loss = []
        self.context = context
        self.log_file = context.logger
        self.args = context.args
        self.last_time_point = None
        self.epoch_time = []
        self.epoch_n_sample = []

    @property
    def cur_epoch(self):
        return len(self.epoch_loss)

    @property
    def cur_iteration_in_epoch(self):
        return len(self.iteration_loss)

    def get_one_camera(self, batched_cameras_uid, shuffle=True):
        args = self.args
        if not self.cur_epoch_cameras:
            if args.local_sampling:
                self.cur_epoch_cameras = self.sample_camera_idx.copy()
            else:
                self.cur_epoch_cameras = list(range(self.camera_size))
            indices = (
                torch.randperm(len(self.cur_epoch_cameras))
                if shuffle
                else torch.arange(len(self.cur_epoch_cameras))
            )
            self.cur_epoch_cameras = [self.cur_epoch_cameras[i] for i in indices]

        self.cur_iteration += 1
        idx = 0
        while self.cameras[self.cur_epoch_cameras[idx]].uid in batched_cameras_uid:
            idx += 1
        camera_idx = self.cur_epoch_cameras.pop(idx)
        return camera_idx, self.cameras[camera_idx]

    def get_nearest_cameras(self, cameras):
        original_uids = {camera.uid for camera in cameras}
        nearest = []
        for camera in cameras:
            if len(camera.nearest_id) <= 4:
                nearest.append(camera)
                continue
            candidates = [
                idx
                for idx in camera.nearest_id
                if self.cameras[idx].uid not in original_uids
            ]
            nearest.append(self.cameras[random.choice(candidates)] if candidates else camera)
        return nearest

    def get_batched_cameras(self, batch_size, shuffle=True, eval=False):
        assert batch_size <= self.camera_size, (
            "Batch size is larger than the number of cameras in the scene."
        )
        cameras = []
        camera_uids = []
        nearest_cameras = []
        for _ in range(batch_size):
            _, camera = self.get_one_camera(camera_uids, shuffle=shuffle)
            cameras.append(camera)
            camera_uids.append(camera.uid)
            if eval:
                continue
            if len(camera.nearest_id) > 4:
                idx = random.sample(camera.nearest_id, 1)[0]
                while self.cameras[idx].uid in camera_uids:
                    idx = random.sample(camera.nearest_id, 1)[0]
                nearest_cameras.append(self.cameras[idx])
            else:
                nearest_cameras.append(camera)
        return cameras, nearest_cameras

    def get_batched_cameras_idx(self, batch_size):
        assert batch_size <= self.camera_size, (
            "Batch size is larger than the number of cameras in the scene."
        )
        indices = []
        camera_uids = []
        for _ in range(batch_size):
            idx, camera = self.get_one_camera(camera_uids)
            camera_uids.append(camera.uid)
            indices.append(idx)
        return indices

    def get_batched_cameras_from_idx(self, idx_list):
        if not hasattr(idx_list, "__iter__"):
            idx_list = [idx_list]
        return [self.cameras[int(i)] for i in idx_list]

    def update_losses(self, losses):
        for loss in losses:
            self.iteration_loss.append(loss)
            if len(self.iteration_loss) % self.camera_size == 0:
                self.epoch_loss.append(
                    sum(self.iteration_loss[-self.camera_size :]) / self.camera_size
                )
                if self.log_file is not None:
                    self.log_file.write(
                        "epoch {} loss: {}\n".format(
                            len(self.epoch_loss), self.epoch_loss[-1]
                        )
                    )
                self.iteration_loss = []
