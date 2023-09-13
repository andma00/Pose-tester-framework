import argparse
import time

import cv2
import numpy as np
import torch

from Old.Frameworks.camera.Benchmark import HWMonitor
from Testing.lightweightHumanPoseEstimationPytorch.models.with_mobilenet import PoseEstimationWithMobileNet
from Testing.lightweightHumanPoseEstimationPytorch.modules.keypoints import extract_keypoints, group_keypoints
from Testing.lightweightHumanPoseEstimationPytorch.modules.load_state import load_state
from Testing.lightweightHumanPoseEstimationPytorch.modules.pose import Pose, track_poses
from Testing.lightweightHumanPoseEstimationPytorch.demo import infer_fast, VideoReader

CHECKPOINT_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/LightweightOpenpose/checkpoint_iter_370000.pth'


# mean = 128, scale = 1/256,
# use opencv to convert to bgr
class LWOpenpose:
    def __init__(self, postprocess=True):
        self.height_size = 256
        self.cpu = True
        self.smooth = True
        self.net = PoseEstimationWithMobileNet()
        checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
        load_state(self.net, checkpoint)

        self.stride = 8
        self.upsample_ratio = 4
        self.num_keypoints = Pose.num_kpts
        self.delay = 0
        self.hwmonitor = HWMonitor('LWOpenpose')
        self.postprocess = postprocess

    def normalizeImage(self, img):
        img = img.astype(np.float32)
        img = img / 256.0
        img = img - 128.0
        return img

    def scaleImg(self, img):
        img = cv2.resize(img, (256, 256))
        return img

    def run(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        width = img.shape[1]
        height = img.shape[0]
        previous_poses = []
        heatmaps, pafs, scale, pad = infer_fast(self.net, img, self.height_size, self.stride, self.upsample_ratio,
                                                self.cpu)
        total_keypoints_num = 0
        all_keypoints_by_type = []
        if self.postprocess:
            return self.iterate(img, heatmaps, pafs, scale, pad, all_keypoints_by_type, width, height, total_keypoints_num)
        else:
            return np.zeros((19, 2))

    def run_video(self, video):

        image_provider = VideoReader(video)
        currentframe = 0
        for img in image_provider:
            startTime = time.time()
            width = img.shape[1]
            height = img.shape[0]
            previous_poses = []
            total_keypoints_num = 0
            all_keypoints_by_type = []
            heatmaps, pafs, scale, pad = infer_fast(self.net, img, self.height_size, self.stride, self.upsample_ratio,
                                                    self.cpu)
            #self.iterate(img, heatmaps, pafs, scale, pad, all_keypoints_by_type, width, height, total_keypoints_num)

            endTime = time.time()
            self.hwmonitor.frameTimes.append(endTime - startTime)
            if (self.hwmonitor.getAverageFrameTime() > self.hwmonitor.timeout):
                print("LWPose : Frame time too high, exiting")
                break

            self.hwmonitor.run()
            #cv2.imshow('Lightweight Human Pose Estimation Python Demo', img)
            currentframe += 1
            print(f'Frame {currentframe} : {endTime - startTime}')
        image_provider.cap.release()
        cv2.destroyAllWindows()

    def iterate(self, img, heatmaps, pafs, scale, pad, all_keypoints_by_type, width, height, total_keypoints_num):
        for kpt_idx in range(self.num_keypoints):  # 19th for bg
            total_keypoints_num += extract_keypoints(heatmaps[:, :, kpt_idx], all_keypoints_by_type,
                                                     total_keypoints_num)

        pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, pafs)
        for kpt_id in range(all_keypoints.shape[0]):
            all_keypoints[kpt_id, 0] = (all_keypoints[kpt_id, 0] * self.stride / self.upsample_ratio - pad[1]) / scale
            all_keypoints[kpt_id, 1] = (all_keypoints[kpt_id, 1] * self.stride / self.upsample_ratio - pad[0]) / scale

        current_poses = []
        for n in range(len(pose_entries)):
            if len(pose_entries[n]) == 0:
                continue
            pose_keypoints = np.ones((self.num_keypoints, 2), dtype=np.float32) * -1
            for kpt_id in range(self.num_keypoints):
                if pose_entries[n][kpt_id] != -1.0:  # keypoint was found
                    pose_keypoints[kpt_id, 0] = all_keypoints[int(pose_entries[n][kpt_id]), 0] / width
                    pose_keypoints[kpt_id, 1] = all_keypoints[int(pose_entries[n][kpt_id]), 1] / height
            pose = Pose(pose_keypoints, pose_entries[n][18])
            current_poses.append(pose)

        # keypoints = extractKeypointsFromPoses(current_poses)
        keypoints = np.zeros((19, 2))
        if len(current_poses) > 0:
            keypoints = current_poses[0].keypoints
        return keypoints

    def extractKeypointsFromPoses(poses):
        keypoints = []
        for pose in poses:
            keypoints.append(pose.keypoints)
        return keypoints
