import deeplake
import cv2
import deeplake
import numpy as np
import Frameworks.camera.Postprocessing as Postprocessing
from Frameworks.camera import Constants, Preprocessing
from Frameworks.camera.OtherBenchmark import OtherBenchmark

ds = deeplake.load("hub://activeloop/lsp-test")
otherBenchmark = OtherBenchmark('PoseNet',
                                'models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite',
                                [257, 257],
                                [1, 9, 17, 9],
                                Constants.MOVENET_EDGES,
                                Constants.LSP_EDGES,
                                Constants.POSENET,
                                Constants.LSP,
                                Constants.LSP_DEVIATION
                                )

rando = 0
image = ds.images[rando].numpy()
groundtruth = ds.keypoints[rando].numpy()
# image = cv2.imread('footage/test_image.jpg')
# groundtruth = np.ones([14, 3])

preds = otherBenchmark.get_preds_verbose(Preprocessing.posenet(image))
keypoints, visibility = Postprocessing.posenet(preds[0],preds[1],image,32)

otherBenchmark.infer_image(image, groundtruth, keypoints)
