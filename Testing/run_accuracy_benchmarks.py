import cv2
import numpy as np
import deeplake
import random

import pandas as pd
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
#frame_indices = random.sample(range(0, 999), sample_amount)
#ds = deeplake.load("hub://activeloop/lsp-test")


def evaluateresultsformodelallsubjects(modelname, subjects):
    ious = np.empty((0, 10))
    maps = np.empty((0, 1))
    for subject in subjects:
        df = pd.read_csv(f'AP_{modelname}_MotionCapture{subject}.csv')
        # get last row as numpy array :
        lastrow = df.iloc[-1].to_numpy()
        # mean of lastrow :
        mean = np.mean(lastrow)
        ious = np.vstack((ious, lastrow))
        maps = np.vstack((maps, mean))
    print(f'average AP.5 for {modelname} is {np.average(ious[:, 0])}')
    print(f'average AP.95 for {modelname} is {np.average(ious[:, -1])}')
    print(f'average map for {modelname} is {np.average(maps)}')


# frame_indices = [10]

SUBJECTS = [
    '',
    '_AWalkaddour',
    '_CAkildyiz',
    '_CMetin',
    '_MZens'
]
MODELNAMES = [
    models.LWOpenPose.modelname,
    models.blazepose.modelname,
    models.openpose.modelname,
    models.detectron.modelname,
    models.mediapipe.modelname,
    models.yolo.modelname,
    models.movenet.modelname
]

for MODEL in MODELNAMES:
        evaluateresultsformodelallsubjects(MODEL, SUBJECTS)

# for SUBJECT in SUBJECTS:
#     FILENAME = f'LSP'
#     VIDEO_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/video.mp4'
#     DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/keypoints.npy'
#
#     #todo also evaluate keypoints_kw for intense
#     ALT_DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/keypoints_kw.npy'
#     # 1 minute at 120 fps
#
#     #totalframes = 60 * 120
#     #MotionCapture = MotionCaptureTool(VIDEO_PATH, DATA_PATH, 0, 0, 2)
#
#     #frame_indices = range(0, MotionCapture.maxFrames-MotionCapture.frameStep ,MotionCapture.frameStep)
#
#     #frame_indices = range(0, totalframes - MotionCapture.frameStep, MotionCapture.frameStep)
#
#     # intense with keypoint_kw
#     #
#     # def preprocess_dataset(i):
#     #     if i >= MotionCapture.maxFrames:
#     #         i = MotionCapture.maxFrames - 1
#     #     image = MotionCapture.getFrame(i)
#     #     groundtruth = MotionCapture.getKeypoints(i)
#     #     groundtruth = groundtruth.astype(np.float32)
#     #
#     #     groundtruth[:, 0] *= image.shape[1]
#     #     groundtruth[:, 1] *= image.shape[0]
#     #
#     #     return image, groundtruth
#
#     def preprocess_dataset(i):
#         image = ds.images[i].numpy()
#         groundtruth = ds.keypoints[i].numpy()
#         groundtruth = groundtruth.astype(np.float32)
#         groundtruth /= 1.75
#         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#
#         return image, groundtruth
#
#     #
#     # for i in frame_indices:
#     #     print(f'Image {i}')
#     #     image, groundtruth = preprocess_dataset(i)
#     #     keypoints = models.lwopenpose.run_image(image)
#     #     models.LWOpenPose.infer_image(image, groundtruth, keypoints, False)
#     # models.LWOpenPose.drawGraphs()
#     # models.LWOpenPose.savePlot(FILENAME)
#     # models.LWOpenPose.saveResultsCSV(FILENAME)
#
#     # for i in frame_indices:
#     #     print(f'Image {i}')
#     #     image, groundtruth = preprocess_dataset(i)
#     #     keypoints = models.detectronPose.run(image)
#     #     print(keypoints.shape)
#     #     models.detectron.infer_image(image, groundtruth, keypoints, False)
#     # models.detectron.drawGraphs()
#     # models.detectron.savePlot(FILENAME)
#     # models.detectron.saveResultsCSV(FILENAME)
#
#     for i in frame_indices:
#         print(f'Image {i}')
#         image, groundtruth = preprocess_dataset(i)
#         keypoints, visibility, padded_image, groundtruth = Postprocessing.movenet(models.movenet, image, groundtruth,
#                                                                                   [192, 192])
#         models.movenet.infer_image(padded_image, groundtruth, keypoints, False)
#     models.movenet.drawGraphs()
#     models.movenet.savePlot(FILENAME)
#     models.movenet.saveResultsCSV(FILENAME)
#
#     for i in frame_indices:
#         print(f'Image {i}')
#         image, groundtruth = preprocess_dataset(i)
#         keypoints = models.mediapipeObject.run(image)
#         if np.sum(keypoints) == 0:
#             print(f'No humans detected in image {i}')
#         models.mediapipe.infer_image(image, groundtruth, keypoints, False)
#     models.mediapipe.drawGraphs()
#     models.mediapipe.savePlot(FILENAME)
#     models.mediapipe.saveResultsCSV(FILENAME)
#
#     for i in frame_indices:
#         print(f'Image {i}')
#         image, groundtruth = preprocess_dataset(i)
#         keypoints = models.yoloBench.run(image)
#         models.yolo.infer_image(image, groundtruth, keypoints, False)
#         print(keypoints.shape)
#     models.yolo.drawGraphs()
#     models.yolo.savePlot(FILENAME)
#     models.yolo.saveResultsCSV(FILENAME)
#
#     for i in frame_indices:
#         print(f'Image {i}')
#         image, groundtruth = preprocess_dataset(i)
#         keypoints, visibility, padded_image, groundtruth = Postprocessing.openpose(models.openpose, image, groundtruth,
#                                                                                    [368, 432])
#         models.openpose.infer_image(padded_image, groundtruth, keypoints, False)
#     models.openpose.drawGraphs()
#     models.openpose.savePlot(FILENAME)
#     models.openpose.saveResultsCSV(FILENAME)

# for i in frame_indices:
#     print(f'Image {i}')
#     image, groundtruth = preprocess_dataset(i)
#     keypoints, visibility, padded_image, groundtruth = Postprocessing.blazepose(models.blazepose, image, groundtruth,
#                                                                                 [256, 256])
#     models.blazepose.infer_image(padded_image, groundtruth, keypoints, False)
# models.blazepose.drawGraphs()
# models.blazepose.savePlot(FILENAME)
# models.blazepose.saveResultsCSV(FILENAME)

# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)

# load csv for model, calculate the mean for thresholds for all subjects :
