
import numpy as np
import cv2

from Old.Frameworks.camera import Preprocessing
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark
from Old.Frameworks.camera import Openpose as op
from Testing.LightweightOpenpose.LWOpenpose import LWOpenpose
from Testing.Mediapipe.Mediapipe import Mediapipe
from Testing.YOLO.YOLO import YOLObench
from Testing.detectronPose.DetectronPose import DetectronPose
from Testing.lightweightHumanPoseEstimationPytorch.modules.keypoints import group_keypoints, extract_keypoints
from Testing.lightweightHumanPoseEstimationPytorch.modules.pose import Pose


def bounding_box(image, keypoints):
    """
    :param image: (np.ndarray) image
    :param keypoints: (np.ndarray) keypoints
    :return: (np.ndarray) image, (np.ndarray) bounding box
    """
    # Get the min and max x and y values
    min_x = np.min(keypoints[:, 0])
    min_y = np.min(keypoints[:, 1])
    max_x = np.max(keypoints[:, 0])
    max_y = np.max(keypoints[:, 1])

    return min_x, min_y, max_x, max_y


def normalizeKeypoints(keypoints, frame):
    # Normalize the keypoints relative to the ROI and scale to image dimensions
    y, x, c = frame.shape
    keypoints /= 255.0
    keypoints = np.multiply(keypoints, [x, y])
    keypoints = np.divide(keypoints, [x, y])
    shaped = np.squeeze(keypoints)

    return shaped

def resize_image_and_keypoints(image, keypoints, target_size):
    original_height, original_width = float(image.shape[0]), float(image.shape[1])
    target_height, target_width = float(target_size[0]), float(target_size[1])

    # Resize image
    #resized_image = tf.image.resize_with_pad(image, int(target_height), int(target_width))
    scale = max(original_height / target_height, original_width / target_width)

    # Calculate padding
    pad_x = (target_width - original_width / scale) / 2
    pad_y = (target_height - original_height / scale) / 2

    # New keypoints list
    new_keypoints = keypoints.copy()
    new_keypoints[:, 0] = (new_keypoints[:, 0] ) / scale + pad_x
    new_keypoints[:, 1] = (new_keypoints[:, 1] ) / scale + pad_y

    return new_keypoints


# image is in image shape
#

class BlazePose(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
    def preprocess(model,image,groundtruth, inputdimensions):
        groundtruth = resize_image_and_keypoints(image,groundtruth,inputdimensions)
        image = image / 255.0
        padded_image = Preprocessing.blazepose(image)
        preds = model.get_preds(padded_image)

        width = image.shape[1]
        height = image.shape[0]

        kpts = []
        visibilities = []

        temp = preds[0]

        for x, y, visibility in zip(temp[::5], temp[1::5], temp[2::5]):
            # Normalize coordinates to [0.0, 1.0]
            kpts.append((x, y))
            visibilities.append(visibility)

        kpts = np.array(kpts)
        #print(f'before {kpts}')
        #kpts = normalizeKeypoints(kpts, image)
        kpts /= 255.0

        padded_image *= 255.0
        #print(f'after {kpts}')

        return np.array(kpts), np.array(visibilities), padded_image, groundtruth


    # X, Y screen projected coordinates are local to the
    # region of interest and range from [0.0, 255.0].
    # Normalize the keypoints relative to the ROI and scale to image dimensions :

class MoveNet(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
    def preprocess(model,image,groundtruth, inputdimensions):
        groundtruth = resize_image_and_keypoints(image,groundtruth,inputdimensions)
        padded_image = Preprocessing.movenet(image)
        preds = model.get_preds(padded_image)

        keypoints_all = []
        kpts_scores = []
        num_instances, _, _, _ = preds.shape
        for idx in range(num_instances):
            kpts_x = preds[0, idx, :, 1]
            kpts_y = preds[0, idx, :, 0]
            # visibility flag
            kpts_scores = preds[0, idx, :, 2]
            kpts_absolute_xy = np.stack(
                [np.array(kpts_x), np.array(kpts_y)], axis=-1)
            # kpts_above_thresh_absolute = kpts_absolute_xy[
            #                              kpts_scores > keypoint_threshold, :]
            # keypoints_all.append(kpts_above_thresh_absolute)
            keypoints_all.append(kpts_absolute_xy)
        if keypoints_all:
            keypoints_xy = np.concatenate(keypoints_all, axis=0)
        else:
            keypoints_xy = np.zeros((0, 17, 2))
        return keypoints_xy, kpts_scores, padded_image, groundtruth

class Openpose(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
    def preprocess(model,image,groundtruth, inputdimensions):
        groundtruth = resize_image_and_keypoints(image,groundtruth,inputdimensions)
        padded_image = Preprocessing.openpose(image)
        preds = model.get_preds(padded_image)

        # image = image.reshape([1, 432, 368, 3])

        heatmaps, pafs = preds[0, :, :, :19], preds[0, :, :, 19:]
        heatmaps = heatmaps.numpy()
        pafs = pafs.numpy()
        humans = op.estimate_pose(heatmaps, pafs)

        # apply non maximum suppression to the heatmap :
        img_copied = np.copy(padded_image)
        image_h, image_w = img_copied.shape[:2]
        # image_h, image_w = inputdimensions

        centers = {}
        keypoints_xy = np.zeros((19, 2))
        visibilities = np.ones((19, 1))
        if len(humans) == 0:
            return keypoints_xy, visibilities, padded_image, groundtruth
        for human in humans:
            part_idxs = human.keys()

            # draw point
            for i in range(18):
                if i not in part_idxs:
                    keypoints_xy[i] = [-1, -1]
                    visibilities[i] = [0]
                    continue
                part_coord = human[i][1]
                center = (part_coord[0] * image_w + 0.5, part_coord[1] * image_h + 0.5)
                centers[i] = center
                keypoints_xy[i] = center
                visibilities[i] = [1]
        # convert keypoints to numpy array of shape (17,2)
        keypoints_xy[:, 0] = (keypoints_xy[:, 0] / image_w)
        keypoints_xy[:, 1] = (keypoints_xy[:, 1] / image_h)
        return keypoints_xy, visibilities, padded_image, groundtruth
    # line integral to get the score of the connection :

class YOLOPose(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
        self.model = YOLObench()
    def preprocess(model,image,groundtruth, inputdimensions):
        keypoints = model.model.run(image)
        visibilities = np.ones((17, 1))
        return keypoints, visibilities, image, groundtruth
class Detectron(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
        self.model = DetectronPose()
    def preprocess(model,image,groundtruth, inputdimensions):
        keypoints = model.model.run(image)
        visibilities = np.ones((17, 1))
        return keypoints, visibilities, image, groundtruth

class MediaPipe(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
        self.model = Mediapipe('image')
    def preprocess(model,image,groundtruth, inputdimensions):
        keypoints = model.model.run(image)
        visibilities = np.ones((33, 1))
        return keypoints, visibilities, image, groundtruth
class LightweightOpenPose(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
        self.model = LWOpenpose()
    def preprocess(model, image, groundtruth, inputdimensions):
        keypoints = model.model.run(image)
        visibilities = np.ones((17, 1))
        return keypoints, visibilities, image, groundtruth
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


class LightweightOpenPoseAlter(OtherBenchmark):
    def __init__(self, modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                 datasetparse, deviationsigmas):
        super().__init__(modelname, modelpath, inputdimensions, outputShape, modeledges, modelparse, datasetedges,
                         datasetparse, deviationsigmas)
        self.num_keypoints = 18
        self.stride = 8
        self.upsample_ratio = 4
        #self.total_keypoints_num = 0
        #self.all_keypoints_by_type = []
    def preprocess(model,image,groundtruth, inputdimensions):
        total_keypoints_num = 0
        all_keypoints_by_type = []
        groundtruth = resize_image_and_keypoints(image,groundtruth,inputdimensions)
        padded_image = Preprocessing.openpose(image)
        #padded_image = cv2.cvtColor(padded_image, cv2.COLOR_BGR2RGB)
        preds = model.get_preds(padded_image)
        heatmaps = preds[0, :, :, :19].numpy()
        pafs = preds[0, :, :, 19:].numpy()
        #pafs = np.transpose(pafs, (1,2,0))
        width, height = image.shape[1], image.shape[0]

        for kpt_idx in range(model.num_keypoints):  # 19th for bg
            total_keypoints_num += extract_keypoints(heatmaps[:, :, kpt_idx], all_keypoints_by_type,
                                                     total_keypoints_num)

        pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, pafs)
        for kpt_id in range(all_keypoints.shape[0]):
            all_keypoints[kpt_id, 0] = (all_keypoints[kpt_id, 0] * model.stride / model.upsample_ratio)
            all_keypoints[kpt_id, 1] = (all_keypoints[kpt_id, 1] * model.stride / model.upsample_ratio)

        current_poses = []
        for n in range(len(pose_entries)):
            if len(pose_entries[n]) == 0:
                continue
            pose_keypoints = np.ones((model.num_keypoints, 2), dtype=np.float32) * -1
            for kpt_id in range(model.num_keypoints):
                if pose_entries[n][kpt_id] != -1.0:  # keypoint was found
                    pose_keypoints[kpt_id, 0] = all_keypoints[int(pose_entries[n][kpt_id]), 0] / width
                    pose_keypoints[kpt_id, 1] = all_keypoints[int(pose_entries[n][kpt_id]), 1] / height
            pose = Pose(pose_keypoints, pose_entries[n][18])
            current_poses.append(pose)

        # keypoints = extractKeypointsFromPoses(current_poses)
        keypoints = np.zeros((19, 2))
        if len(current_poses) > 0:
            keypoints = current_poses[0].keypoints
        visibilities = np.ones((17, 1))
        return keypoints, visibilities, padded_image, groundtruth
    # line integral to get the score of the connection :
