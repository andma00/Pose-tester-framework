import numpy as np


def blazepose(image, preds, inputdimensions):
    # get bounding box:

    width = image.shape[1]
    height = image.shape[0]
    kpts = []
    # We get the predictions with the shape (1,195) and take each 5th and every 5th with offset of 1 value and pair
    # the xy together in a kpts list
    temp = preds[0]

    for x, y in zip(temp[::5], temp[1::5]):
        # print((x, y))
        kpts.append(((x / 255) * width, ((y / 255) * height)))
    return np.array(kpts)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def movenet(image, preds, inputdimensions):
    keypoints_all = []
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
    return keypoints_xy
