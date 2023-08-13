import numpy as np

import Old.Frameworks.camera.Postprocessing as Postprocessing
from Old.Frameworks.camera import Constants
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark

from Testing.Mediapipe.Mediapipe import Mediapipe
from Testing.MotionCapture.MotionCaptureUtil import MotionCaptureTool
from Testing.YOLO.YOLO import YOLObench
from Testing.LightweightOpenpose.LWOpenpose import LWOpenpose
from Testing.detectronPose.DetectronPose import DetectronPose

yoloBench = YOLObench()
mediapipeObject = Mediapipe()
lwopenpose = LWOpenpose()
detectronPose = DetectronPose()


DATASET_POINTS = Constants.LSP
DATASET_EDGES = Constants.LSP_EDGES
DATASET_DEVIATION = Constants.LSP_DEVIATION

# DATASET_POINTS = Constants.MOCAP
# DATASET_EDGES = Constants.MOCAP_EDGES
# DATASET_DEVIATION = Constants.MOCAP_DEVIATION


openpose = OtherBenchmark('OpenPose',
                          '/home/andreas/PycharmProjects/pythonProject2/Testing/models/openpose_ildoonet.tflite',
                          [368, 432], [1, 46, 54, 57], Constants.OPENPOSE_EDGES, Constants.OPENPOSE, DATASET_EDGES,
                          DATASET_POINTS, DATASET_DEVIATION)

movenet = OtherBenchmark('MoveNet',
                         '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
                         [192, 192], [1, 1, 17, 3], Constants.MOVENET_EDGES, Constants.MOVENET, DATASET_EDGES,
                         DATASET_POINTS, DATASET_DEVIATION)
blazepose = OtherBenchmark('BlazePose',
                           '/home/andreas/PycharmProjects/pythonProject2/Testing/models/blazepose_model_lite_float32.tflite',
                           [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE, DATASET_EDGES,
                           DATASET_POINTS, DATASET_DEVIATION)

mediapipe = OtherBenchmark('MediaPipe', '', [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE,
                           DATASET_EDGES, DATASET_POINTS, DATASET_DEVIATION)

yolo = OtherBenchmark('YOLO v8', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO, DATASET_EDGES,
                      DATASET_POINTS, DATASET_DEVIATION)

detectron = OtherBenchmark('Detectron', '', [640, 320], [1, 17, 2], Constants.COCO_EDGES, Constants.COCO, DATASET_EDGES,
                           DATASET_POINTS, DATASET_DEVIATION)

LWOpenPose = OtherBenchmark('Lightweight OpenPose', '', [256, 256], [17, 2], Constants.OPENPOSE_EDGES,
                            Constants.OPENPOSE, DATASET_EDGES, DATASET_POINTS, DATASET_DEVIATION)

