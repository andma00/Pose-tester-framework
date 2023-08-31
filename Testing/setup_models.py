import numpy as np

from Old.Frameworks.camera import Constants
import Testing.Models as Models
from Testing.MotionCapture.MotionCaptureUtil import MotionCaptureTool

import cv2
import deeplake
import random

# TODO show which images have NO humans detected
# image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image5.jpg')
# groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])
# rando = random.randrange(0, 1000)
# image = ds.images[rando].numpy()
# groundtruth = ds.keypoints[rando].numpy()

# frame_indices = [10]

dataset = 'MOCAP'
#dataset = 'LSP'

DATASET_POINTS = None
DATASET_EDGES = None
DATASET_DEVIATION = None
indices = []

SUBJECTS = [
    'AMa',
    'AWalkaddour',
    'CAkildyiz',
    'CMetin',
    'MZens'
]
def preprocess_dataset(i):
    pass

if dataset == 'LSP':
    DATASET_POINTS = Constants.LSP
    DATASET_EDGES = Constants.LSP_EDGES
    DATASET_DEVIATION = Constants.LSP_DEVIATION
    # 250 for accuracy benchmark
    sample_amount = 50
    random.seed(1)
    indices = random.sample(range(0, 999), sample_amount)

    ds = deeplake.load("hub://activeloop/lsp-test")
    def preprocess_dataset(i):
        image = ds.images[i].numpy()
        groundtruth = ds.keypoints[i].numpy()
        groundtruth = groundtruth.astype(np.float32)
        groundtruth /= 1.75
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image, groundtruth

elif dataset == 'MOCAP':
    #
    # # todo also evaluate keypoints_kw for intense
    #ALT_DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/keypoints_kw.npy'

    DATASET_POINTS = Constants.MOCAP
    DATASET_EDGES = Constants.MOCAP_EDGES
    DATASET_DEVIATION = Constants.MOCAP_DEVIATION

    #default = 2, robustness = 5, slow models = 10
    MotionCapture = MotionCaptureTool(SUBJECTS,0,0,10)

    #totalframes = 60 * 120
    #indices = range(0, totalframes - MotionCapture.frameStep, MotionCapture.frameStep)
    def preprocess_dataset(i):
        if i >= MotionCapture.maxFrames:
            i = MotionCapture.maxFrames - MotionCapture.frameStep
        image = MotionCapture.getFrame(i)
        groundtruth = MotionCapture.getKeypoints(i)
        groundtruth = groundtruth.astype(np.float32)

        groundtruth[:, 0] *= image.shape[1]
        groundtruth[:, 1] *= image.shape[0]

        return image, groundtruth

openpose = Models.Openpose('OpenPose',
                          '/home/andreas/PycharmProjects/pythonProject2/Testing/models/openpose_ildoonet.tflite',
                          [368, 432], [1, 46, 54, 57], Constants.OPENPOSE_EDGES, Constants.OPENPOSE, DATASET_EDGES,
                          DATASET_POINTS, DATASET_DEVIATION)

movenet = Models.MoveNet('MoveNet',
                         '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
                         [192, 192], [1, 1, 17, 3], Constants.MOVENET_EDGES, Constants.MOVENET, DATASET_EDGES,
                         DATASET_POINTS, DATASET_DEVIATION)
blazepose = Models.BlazePose('BlazePose',
                           '/home/andreas/PycharmProjects/pythonProject2/Testing/models/blazepose_model_lite_float32.tflite',
                           [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE, DATASET_EDGES,
                           DATASET_POINTS, DATASET_DEVIATION)

mediapipe = Models.MediaPipe('MediaPipe', '', [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE,
                           DATASET_EDGES, DATASET_POINTS, DATASET_DEVIATION)

yolo = Models.YOLOPose('YOLO v8', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO, DATASET_EDGES,
                      DATASET_POINTS, DATASET_DEVIATION)

detectron = Models.Detectron('Detectron', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO, DATASET_EDGES,
                           DATASET_POINTS, DATASET_DEVIATION)
densePose = Models.DensePose('densePose', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO, DATASET_EDGES,
                             DATASET_POINTS, DATASET_DEVIATION)

lwopenpose = Models.LightweightOpenPose('Lightweight OpenPose', '', [256, 256], [17, 2], Constants.OPENPOSE_EDGES,
                                        Constants.OPENPOSE, DATASET_EDGES, DATASET_POINTS, DATASET_DEVIATION)


