import numpy as np
import cv2

from Old.Frameworks.camera import Constants
import Testing.Models as Models
from Testing.MotionCapture.MotionCaptureUtil import MotionCaptureTool

import deeplake
import random

# TODO show which images have NO humans detected

#### debug
# image = cv2.imread('/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/test_image5.jpg')
# groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])
# rando = random.randrange(0, 1000)
# image = ds.images[rando].numpy()
# groundtruth = ds.keypoints[rando].numpy()
# frame_indices = [10]

class Setup:
    def __init__(self,dataset,sample_amount=250,framestep=2,has_subjects=False):
        self.models = []
        self.dataset = dataset
        self.sample_amount = sample_amount
        self.framestep = framestep

        self.DATASET_POINTS = None
        self.DATASET_EDGES = None
        self.DATASET_DEVIATION = None
        self.indices = []
        self.has_subjects = has_subjects

        self.SUBJECTS = [
            'AMa',
            'AWalkaddour',
            'CAkildyiz',
            'CMetin',
            'MZens'
        ]

        if self.dataset == 'LSP':
            self.ds = deeplake.load("hub://activeloop/lsp-test")
            self.DATASET_POINTS = Constants.LSP
            self.DATASET_EDGES = Constants.LSP_EDGES
            self.DATASET_DEVIATION = Constants.LSP_DEVIATION
            self.indices = random.sample(range(0, 999), sample_amount)

        elif self.dataset == 'MOCAP' or self.dataset == 'INTENSE':
            #
            #ALT_DATA_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/keypoints_kw.npy'

            self.DATASET_POINTS = Constants.MOCAP
            self.DATASET_EDGES = Constants.MOCAP_EDGES
            self.DATASET_DEVIATION = Constants.MOCAP_DEVIATION

            #default = 2, robustness = 5, slow models = 10
            self.MotionCapture = MotionCaptureTool(0,0,self.framestep,self.dataset)
            self.MotionCapture.load_video('AMa')
            self.indices = range(0,self.MotionCapture.maxFrames-1, framestep)

    def preprocess_dataset(self,i):
        if self.dataset == 'LSP':
            image = self.ds.images[i].numpy()
            groundtruth = self.ds.keypoints[i].numpy()
            groundtruth = groundtruth.astype(np.float32)
            groundtruth /= 1.75
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            return image, groundtruth
        elif self.dataset == 'MOCAP' or self.dataset == 'INTENSE':
            image = self.MotionCapture.getFrame(i)
            groundtruth = self.MotionCapture.getKeypoints(i)
            groundtruth = groundtruth.astype(np.float32)

            groundtruth[:, 0] *= image.shape[1]
            groundtruth[:, 1] *= image.shape[0]

            return image, groundtruth

    def setup_models(self):
        openpose = Models.Openpose('OpenPose',
                                  '/home/andreas/PycharmProjects/pythonProject2/Testing/models/openpose_ildoonet.tflite',
                                   [368, 432], [1, 46, 54, 57], Constants.OPENPOSE_EDGES, Constants.OPENPOSE,
                                   self.DATASET_EDGES,
                                   self.DATASET_POINTS, self.DATASET_DEVIATION)

        movenet = Models.MoveNet('MoveNet',
                                 '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
                                 [192, 192], [1, 1, 17, 3], Constants.MOVENET_EDGES, Constants.MOVENET,
                                 self.DATASET_EDGES,
                                 self.DATASET_POINTS, self.DATASET_DEVIATION)
        blazepose = Models.BlazePose('BlazePose',
                                   '/home/andreas/PycharmProjects/pythonProject2/Testing/models/blazepose_model_lite_float32.tflite',
                                     [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE,
                                     self.DATASET_EDGES,
                                     self.DATASET_POINTS, self.DATASET_DEVIATION)

        mediapipe = Models.MediaPipe('MediaPipe', '', [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE,
                                     self.DATASET_EDGES, self.DATASET_POINTS, self.DATASET_DEVIATION)

        yolo = Models.YOLOPose('YOLO v8', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO,
                               self.DATASET_EDGES,
                               self.DATASET_POINTS, self.DATASET_DEVIATION)

        detectron = Models.Detectron('Detectron', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO,
                                     self.DATASET_EDGES,
                                     self.DATASET_POINTS, self.DATASET_DEVIATION)
        lwopenpose = Models.LightweightOpenPose('Lightweight OpenPose', '', [256, 256], [17, 2], Constants.OPENPOSE_EDGES,
                                                Constants.OPENPOSE, self.DATASET_EDGES, self.DATASET_POINTS,
                                                self.DATASET_DEVIATION)
        self.models = [
            movenet,
            blazepose,
            mediapipe,
            openpose,
            yolo,
            detectron,
            lwopenpose
        ]


