import numpy as np
import math
import itertools
from collections import defaultdict

from scipy.ndimage import maximum_filter

from Frameworks.camera import Openpose


def blazepose(image, preds, inputdimensions):
    # get bounding box:

    width = image.shape[1]
    height = image.shape[0]
    kpts = []
    visibilities = []
    # We get the predictions with the shape (1,195) and take each 5th and every 5th with offset of 1 value and pair
    # the xy together in a kpts list
    temp = preds[0]

    for x, y, visibility in zip(temp[::5], temp[1::5], temp[2::5]):
        # print((x, y))
        kpts.append(((x / 255) * width, ((y / 255) * height)))
        visibilities.append(visibility)

    return np.array(kpts), np.array(visibilities)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def movenet(image, preds, inputdimensions):
    keypoints_all = []
    kpts_scores = []
    num_instances, _, _, _ = preds.shape
    for idx in range(num_instances):
        kpts_x = preds[0, idx, :, 1]
        kpts_y = preds[0, idx, :, 0]
        # visibility flag
        kpts_scores = preds[0, idx, :, 2]
        kpts_absolute_xy = np.stack(
            [image.shape[1] * np.array(kpts_x), image.shape[0] * np.array(kpts_y)], axis=-1)
        # kpts_above_thresh_absolute = kpts_absolute_xy[
        #                              kpts_scores > keypoint_threshold, :]
        # keypoints_all.append(kpts_above_thresh_absolute)
        keypoints_all.append(kpts_absolute_xy)
    if keypoints_all:
        keypoints_xy = np.concatenate(keypoints_all, axis=0)
    else:
        keypoints_xy = np.zeros((0, 17, 2))
    return keypoints_xy, kpts_scores


def openpose(image, preds, inputdimensions):

    # image = image.reshape([1, 432, 368, 3])

    heatmaps, pafs = preds[0, :, :, :19], preds[0, :, :, 19:]
    heatmaps = heatmaps.numpy()
    pafs = pafs.numpy()
    humans = Openpose.estimate_pose(heatmaps, pafs)

    # apply non maximum suppression to the heatmap :
    img_copied = np.copy(image)
    image_h, image_w = img_copied.shape[:2]
    centers = {}
    keypoints_xy = np.zeros((19, 2))
    visibilities = []
    for human in humans:
        part_idxs = human.keys()

        # draw point
        for i in range(18):
            if i not in part_idxs:
                visibilities.append(0)
                keypoints_xy[i] = [-1,-1]
                continue
            part_coord = human[i][1]
            center = (part_coord[0] * image_w + 0.5, part_coord[1] * image_h + 0.5)
            centers[i] = center
            keypoints_xy[i] = center
            visibilities.append(1)
    # convert keypoints to numpy array of shape (17,2)
    keypoints_xy = np.array(keypoints_xy)
    return keypoints_xy, visibilities
    # line integral to get the score of the connection :


def posenet(heatmaps, offsets, image, output_stride):
    heatmap_data = heatmaps[0]
    offset_data = offsets[0]
    joint_num = heatmap_data.shape[-1]
    pose_kps = np.zeros((joint_num, 2), np.float32)
    visible_kps = np.zeros((joint_num, 1), np.float32)

    for i in range(heatmap_data.shape[-1]):
        joint_heatmap = heatmap_data[..., i]
        max_val_pos = np.squeeze(np.argwhere(joint_heatmap == np.max(joint_heatmap)))
        remap_pos = np.array(max_val_pos / output_stride * 257, dtype=np.float32)
        pose_kps[i, 1] = (remap_pos[0] + offset_data[max_val_pos[0], max_val_pos[1], i]) / 257.0 * image.shape[0]
        pose_kps[i, 0] = (remap_pos[1] + offset_data[max_val_pos[0], max_val_pos[1], i + joint_num]) / 257.0 * \
                         image.shape[1]
        visible_kps[i, 0] = 1 if np.max(joint_heatmap) > 0.1 else 0

    return pose_kps, visible_kps
