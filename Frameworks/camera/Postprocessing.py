import numpy as np
import math
import itertools
from collections import defaultdict

from scipy.ndimage import maximum_filter


def blazepose(image, preds, inputdimensions):
    # get bounding box:

    width = image.shape[1]
    height = image.shape[0]
    kpts = []
    visibility = []
    # We get the predictions with the shape (1,195) and take each 5th and every 5th with offset of 1 value and pair
    # the xy together in a kpts list
    temp = preds[0]

    for x, y, visibility in zip(temp[::5], temp[1::5], temp[2::5]):
        # print((x, y))
        kpts.append(((x / 255) * width, ((y / 255) * height)))
        visibility.append(visibility)

    return np.array(kpts), np.array(visibility)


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
    # apply non maximum suppression to the heatmap :
    img_copied = np.copy(image)
    image_h, image_w = img_copied.shape[:2]
    centers = {}
    keypoints_xy = []
    visibilities = []
    for human in preds:
        part_idxs = human.keys()

        # draw point
        for i in range(18):
            if i not in part_idxs:
                visibilities.append(0)
                keypoints_xy.append((-1, -1))
                continue
            part_coord = human[i][1]
            center = (part_coord[0] * image_w + 0.5, part_coord[1] * image_h + 0.5)
            centers[i] = center
            keypoints_xy.append(center)
            visibilities.append(1)
    # convert keypoints to numpy array of shape (17,2)
    keypoints_xy = np.array(keypoints_xy)
    return keypoints_xy, visibilities
    # line integral to get the score of the connection :


def posenet(heatmaps, offsets, image, output_stride):
    heatmap_data = heatmaps[0]
    offset_data = offsets[0]
    # rotate heatmap data 90 degrees :
    joint_num = heatmap_data.shape[-1]
    pose_kps = np.zeros((joint_num, 2), np.float32)
    visible_kps = np.zeros((joint_num, 1), np.float32)

    for i in range(heatmap_data.shape[-1]):

        joint_heatmap = heatmap_data[..., i]
        max_val_pos = np.squeeze(np.argwhere(joint_heatmap == np.max(joint_heatmap)))
        remap_pos = np.array(max_val_pos / output_stride * 257, dtype=np.float32)
        pose_kps[i, 1] = (remap_pos[0] + offset_data[max_val_pos[0], max_val_pos[1], i] ) / 257.0 * image.shape[0]
        pose_kps[i, 0] = (remap_pos[1] + offset_data[max_val_pos[0], max_val_pos[1], i + joint_num]) / 257.0 * image.shape[1]
        visible_kps[i, 0] = 1 if np.max(joint_heatmap) > 0.1 else 0

    return pose_kps , visible_kps

# def posenet(heatmaps, offsets, image, output_stride):
#     width = image.shape[1]
#     height = image.shape[0]
#     scores = sigmoid(heatmaps[0])
#     # scores = heatmaps
#     num_keypoints = scores.shape[2]
#     heatmap_positions = []
#     offset_vectors = []
#     confidences = []
#     for ki in range(0, num_keypoints):
#         x, y = np.unravel_index(np.argmax(scores[:, :, ki]), scores[:, :, ki].shape)
#         confidences.append(scores[x, y, ki])
#         offset_vector = (offsets[0, y, x, ki], offsets[0, y, x, num_keypoints + ki])
#         heatmap_positions.append((x, y))
#         offset_vectors.append(offset_vector)
#     image_positions = np.add(np.array(heatmap_positions) * output_stride, offset_vectors)
#     keypoints = [(pos[1] / 257.0 * height, pos[0] / 257.0 * width) for i, pos in
#                  enumerate(image_positions)]
#
#     return np.array(keypoints), np.array(confidences)
