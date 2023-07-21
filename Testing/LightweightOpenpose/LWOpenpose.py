import argparse

import cv2
import numpy as np
import torch


from Testing.lightweightHumanPoseEstimationPytorch.models.with_mobilenet import PoseEstimationWithMobileNet
from Testing.lightweightHumanPoseEstimationPytorch.modules.keypoints import extract_keypoints, group_keypoints
from Testing.lightweightHumanPoseEstimationPytorch.modules.load_state import load_state
from Testing.lightweightHumanPoseEstimationPytorch.modules.pose import Pose, track_poses
from Testing.lightweightHumanPoseEstimationPytorch.demo import infer_fast

CHECKPOINT_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/LightweightOpenpose/checkpoint_iter_370000.pth'


# mean = 128, scale = 1/256,
# use opencv to convert to bgr
def normalizeImage(img):
    img = img.astype(np.float32)
    img = img / 256.0
    img = img - 128.0
    return img

def scaleImg(img):
    img = cv2.resize(img, (256, 256))
    return img

def run(img):
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    width = img.shape[1]
    height = img.shape[0]
    #img = normalizeImage(img)
    #img = scaleImg(img)

    height_size = 256
    cpu = True
    smooth = True
    net = PoseEstimationWithMobileNet()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
    load_state(net, checkpoint)

    stride = 8
    upsample_ratio = 4
    num_keypoints = Pose.num_kpts
    previous_poses = []
    delay = 1
    heatmaps, pafs, scale, pad = infer_fast(net, img, height_size, stride, upsample_ratio, cpu)

    total_keypoints_num = 0
    all_keypoints_by_type = []
    for kpt_idx in range(num_keypoints):  # 19th for bg
        total_keypoints_num += extract_keypoints(heatmaps[:, :, kpt_idx], all_keypoints_by_type, total_keypoints_num)

    pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, pafs)
    for kpt_id in range(all_keypoints.shape[0]):
        all_keypoints[kpt_id, 0] = (all_keypoints[kpt_id, 0] * stride / upsample_ratio - pad[1]) / scale
        all_keypoints[kpt_id, 1] = (all_keypoints[kpt_id, 1] * stride / upsample_ratio - pad[0]) / scale

    current_poses = []
    for n in range(len(pose_entries)):
        if len(pose_entries[n]) == 0:
            continue
        pose_keypoints = np.ones((num_keypoints, 2), dtype=np.float32) * -1
        for kpt_id in range(num_keypoints):
            if pose_entries[n][kpt_id] != -1.0:  # keypoint was found
                pose_keypoints[kpt_id, 0] = all_keypoints[int(pose_entries[n][kpt_id]), 0] / width
                pose_keypoints[kpt_id, 1] = all_keypoints[int(pose_entries[n][kpt_id]), 1] / height
        pose = Pose(pose_keypoints, pose_entries[n][18])
        current_poses.append(pose)

    #keypoints = extractKeypointsFromPoses(current_poses)
    keypoints = current_poses[0].keypoints

    return keypoints

def extractKeypointsFromPoses(poses):
    keypoints = []
    for pose in poses:
        keypoints.append(pose.keypoints)
    return keypoints
