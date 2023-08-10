import cv2
import numpy as np
import Testing.fastposeTest as fastposeTest
import deeplake
import random
import tensorflow as tf

import Old.Frameworks.camera.Postprocessing as Postprocessing
import setup_models as models
from Testing.MotionCapture.MotionCaptureUtil import MotionCaptureTool

# TODO show which images have NO humans detected
# image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image5.jpg')
# groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])
# rando = random.randrange(0, 1000)
# image = ds.images[rando].numpy()
# groundtruth = ds.keypoints[rando].numpy()

sample_amount = 250
random.seed(1)
frame_indices = random.sample(range(0, 999), sample_amount)
ds = deeplake.load("hub://activeloop/lsp-test")

VIDEO_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/AMa/video.mp4'
DATA_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/AMa/keypoints.npy'


MotionCapture =  MotionCaptureTool(VIDEO_PATH,DATA_PATH,0,5,10)
#frame_indices = range(0, MotionCapture.maxFrames-MotionCapture.frameStep ,MotionCapture.frameStep)
#frame_indices = [10]

def preprocess_dataset(i):
    image = ds.images[i].numpy()
    groundtruth = ds.keypoints[i].numpy()
    groundtruth = groundtruth.astype(np.float32)
    groundtruth /= 1.75
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image, groundtruth

# def preprocess_dataset(i):
#     if i >= MotionCapture.maxFrames:
#         i = MotionCapture.maxFrames - 1
#     image = MotionCapture.getFrame(i)
#     groundtruth = MotionCapture.getKeypoints(i)
#     groundtruth = groundtruth.astype(np.float32)
#
#     groundtruth[:,0] *= image.shape[1]
#     groundtruth[:,1] *= image.shape[0]
#
#     return image, groundtruth

for i in frame_indices:
    print(f'Image {i}')
    image, groundtruth = preprocess_dataset(i)
    keypoints, visibility, padded_image, groundtruth = Postprocessing.movenet(models.movenet, image, groundtruth, [192, 192])
    models.movenet.infer_image(padded_image, groundtruth, keypoints, True)
models.movenet.drawGraphs()

# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.mediapipeObject.run(image)
#     if np.sum(keypoints) == 0:
#         print(f'No humans detected in image {i}')
#     models.mediapipe.infer_image(image, groundtruth, keypoints, False)
# models.mediapipe.drawGraphs()

# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.lwopenpose.run_image(image)
#     models.LWOpenPose.infer_image(image, groundtruth, keypoints, False)
# models.LWOpenPose.drawGraphs()
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.detectronPose.run(image)
#     print(keypoints.shape)
#     models.detectron.infer_image(image, groundtruth, keypoints, False)
# models.detectron.drawGraphs()
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints = models.yoloBench.run(image)
#     models.yolo.infer_image(image, groundtruth, keypoints, False)
#     print(keypoints.shape)
# models.yolo.drawGraphs()
#
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.openpose(models.openpose, image, groundtruth, [368, 432])
#     models.openpose.infer_image(padded_image, groundtruth, keypoints, False)
# models.openpose.drawGraphs()
#
#
# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.blazepose(models.blazepose, image, groundtruth,
#                                                                                 [256, 256])
#     models.blazepose.infer_image(padded_image, groundtruth, keypoints, False)
# models.blazepose.drawGraphs()


# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)
