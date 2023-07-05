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
    return keypoints_xy , kpts_scores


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
    return keypoints_xy , visibilities
    # line integral to get the score of the connection :




def lineintegral(x1, y1, x2, y2, pafX, pafY):
    # building the vectors
    dx, dy = x2 - x1, y2 - y1
    normVec = math.sqrt(dx ** 2 + dy ** 2)
    vx, vy = dx / normVec, dy / normVec

    # sampling
    num_samples = 10
    xs = np.arange(x1, x2, dx / num_samples).astype(np.int8)
    ys = np.arange(y1, y2, dy / num_samples).astype(np.int8)

    # evaluating on the field
    pafXs = pafX[ys, xs]
    pafYs = pafY[ys, xs]

    # integral
    score = sum(pafXs * vx + pafYs * vy) / num_samples
    return score


def merging(connections_by_human, human_conns_to_human_parts):
    no_merge_cache = defaultdict(list)
    empty_set = set()

    while True:
        is_merged = False

        for h1, h2 in itertools.combinations(connections_by_human.keys(), 2):
            for c1, c2 in itertools.product(connections_by_human[h1], connections_by_human[h2]):
                # if two humans share a part (same part idx and coordinates), merge those humans
                if set(c1['partCoordsAndIdx']) & set(c2['partCoordsAndIdx']) != empty_set:
                    is_merged = True
                    # extend human1 connections with human2 connections
                    connections_by_human[h1].extend(connections_by_human[h2])
                    connections_by_human.pop(h2)  # delete human2
                    break

        if not is_merged:  # if no more mergings are possible, then break
            break

    # describe humans as a set of parts, not as a set of connections
    humans = [human_conns_to_human_parts(human_conns) for human_conns in connections_by_human.values()]
    return humans


# non maximum suppression :
def nms(heatmap, window_size=3):
    part_candidates = heatmap * (heatmap == maximum_filter(heatmap, footprint=np.ones((window_size, window_size))))
    return part_candidates

def assignment():
    connection = []
    used_idx1, used_idx2 = [], []
    # sort possible connections by score, from maximum to minimum
    for conn_candidate in sorted(connection_temp, key=lambda x: x['score'], reverse=True):
        # check not connected
        if conn_candidate['idx'][0] in used_idx1 or conn_candidate['idx'][1] in used_idx2:
            continue
        connection.append(conn_candidate)
        used_idx1.append(conn_candidate['idx'][0])
        used_idx2.append(conn_candidate['idx'][1])


