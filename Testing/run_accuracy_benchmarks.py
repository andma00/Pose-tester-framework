import cv2
import numpy as np
import Old.Frameworks.camera.Postprocessing as Postprocessing
from Old.Frameworks.camera import Constants, Preprocessing
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark
from Testing.Mediapipe import Mediapipe
import deeplake
import random

DATASET_POINTS = Constants.LSP
DATASET_EDGES = Constants.LSP_EDGES
DATASET_DEVIATION = Constants.LSP_DEVIATION

posenet = OtherBenchmark('PoseNet',
                         'models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite',
                         [257, 257],
                         [1, 9, 17, 9],
                         Constants.MOVENET_EDGES,
                         DATASET_EDGES,
                         Constants.POSENET,
                         DATASET_POINTS,
                         DATASET_DEVIATION
                         )
openpose = OtherBenchmark(
    'OpenPose',
    'models/openpose_ildoonet.tflite',
    [368, 432],
    [1, 46, 54, 57],
    Constants.OPENPOSE_EDGES,
    DATASET_EDGES,
    Constants.OPENPOSE,
    DATASET_POINTS,
    DATASET_DEVIATION
)

movenet = OtherBenchmark(
    'MoveNet',
    'models/lite-model_movenet_singlepose_lightning_3.tflite',
    [192, 192],
    [1, 1, 17, 3],
    Constants.MOVENET_EDGES,
    DATASET_EDGES,
    Constants.MOVENET,
    DATASET_POINTS,
    DATASET_DEVIATION
)

blazepose = OtherBenchmark(
    'BlazePose',
    'models/blazepose_model_lite_float32.tflite',
    [256, 256],
    [1, 195],
    Constants.BLAZEPOSE_EDGES,
    DATASET_EDGES,
    Constants.BLAZEPOSE,
    DATASET_POINTS,
    DATASET_DEVIATION
)

ds = deeplake.load("hub://activeloop/lsp-test")
rando = random.randrange(0, 1000)
# rando = 0
image = ds.images[rando].numpy()
groundtruth = ds.keypoints[rando].numpy()

# TODO this proves that the model output doesnt scale with width
#image = cv2.imread('footage/test_image5.jpg')
#groundtruth = np.random.rand(14, 3) * np.array([image.shape[1], image.shape[0],1])

#
# preds = posenet.get_preds_verbose(Preprocessing.posenet(image))
# keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,8)
# posenet.infer_image(image, groundtruth, keypoints)
#
# preds = openpose.get_preds(Preprocessing.openpose(image))
# keypoints, visibility = Postprocessing.openpose(image,preds,[368,432])
# openpose.infer_image(image, groundtruth, keypoints)
#
# preds = movenet.get_preds(Preprocessing.movenet(image))
# keypoints, visibility = Postprocessing.movenet(image,preds,[192,192])
# movenet.infer_image(image, groundtruth, keypoints)

# preds = blazepose.get_preds(Preprocessing.blazepose(image))
# keypoints, visibility = Postprocessing.blazepose(image, preds, [256, 256])
# add medipipe here fail
keypoints = Mediapipe.run(image)[:, :2]
blazepose.infer_image(image, groundtruth, keypoints)
# blazepose.infer_image(image, groundtruth, keypoints)
