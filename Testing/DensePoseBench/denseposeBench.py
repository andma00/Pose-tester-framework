import time

import torch, detectron2

from Old.Frameworks.camera.Benchmark import HWMonitor
from Testing.DensePoseBench import config
from Testing.Stopwatch import Stopwatch

TORCH_VERSION = ".".join(torch.__version__.split(".")[:2])
CUDA_VERSION = torch.__version__.split("+")[-1]
print("torch: ", TORCH_VERSION, "; cuda: ", CUDA_VERSION)
print("detectron2:", detectron2.__version__)

from detectron2.utils.logger import setup_logger

setup_logger()

# import some common libraries
import numpy as np
import os, json, cv2, random

# import some common detectron2 utilities
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
from projects.DensePose.densepose import add_densepose_config

class densepose:
    def __init__(self):


        cfg = get_cfg()
        # # add project-specific config (e.g., TensorMask) here if you're not running a model in detectron2's core library
        #cfg.merge_from_file(model_zoo.get_config_file("densepose/DensePose_ResNet50_FPN_s1x.yaml"))
        add_densepose_config(cfg)
        cfg.merge_from_file("/home/andreas/PycharmProjects/pythonProject2/Testing/detectron2/projects/DensePose/configs/densepose_rcnn_R_50_FPN_DL_s1x.yaml")
        #cfg.MODEL.WEIGHTS = "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/143908701/model_final_dd99d2.pkl"
        #cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # set threshold for this model
        # # Find a model from detectron2's model zoo. You can use the https://dl.fbaipublicfiles... url as well
        #cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
        cfg.MODEL.DEVICE = 'cpu'
        self.predictor = DefaultPredictor(cfg)
        self.hwmonitor = HWMonitor('DensePoseBench')
    def run(self,image):
        width = image.shape[1]
        height = image.shape[0]
        outputs = self.predictor(image)
        keypoints = np.zeros((17, 3))
        if len(outputs["instances"].pred_keypoints) == 0:
            return keypoints[:, :2]
        keypoints = outputs["instances"].pred_keypoints[0].numpy()
        keypoints[:, 0] = keypoints[:, 0] / width
        keypoints[:, 1] = keypoints[:, 1] / height

        return keypoints[:, :2]

    def run_video(self,videoPath):
        cap = cv2.VideoCapture(videoPath)
        cfg = get_cfg()
        # add project-specific config (e.g., TensorMask) here if you're not running a model in detectron2's core library
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # set threshold for this model
        # Find a model from detectron2's model zoo. You can use the https://dl.fbaipublicfiles... url as well
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
        cfg.MODEL.DEVICE = 'cpu'
        predictor = DefaultPredictor(cfg)
        keypoints = []
        currentframe = 0
        while cap.isOpened():
            success, image = cap.read()
            startTime = time.time()
            if not success:
                print("Video ended")
                break
            predictor(image)

            endTime = time.time()
            self.hwmonitor.frameTimes.append(endTime - startTime)
            if (self.hwmonitor.getAverageFrameTime() > self.hwmonitor.timeout) :
                print("Detectron : Frame time too high, exiting")
                break

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            self.hwmonitor.run()
            currentframe += 1
            print(f'Frame {currentframe} : {endTime - startTime}')
            #cv2.imshow('Frame', image)
        cap.release()
        cv2.destroyAllWindows()
