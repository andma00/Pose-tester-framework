import random

import cv2
import deeplake
import numpy as np

from Frameworks.camera import Postprocessing, Constants, Preprocessing, Openpose
from Frameworks.camera.OtherBenchmark import OtherBenchmark

# TODO Deeplake
# print(ds.tensors.keys())

# videoplayer = Benchmark(
#     modelname='BlazePose',
#     modelpath='Frameworks/models/model_float32.tflite',
#     inputdimensions=[256, 256],
#     outputShape=[1, 195]
# )
# videoplayer.run_performance_benchmark(footage_path='Frameworks/footage/01-Home-LegsNotVisible.mkv')


otherBenchmark = OtherBenchmark(
    'OpenPose',
    'models/openpose_ildoonet.tflite',
    [368, 432],
    [1, 46, 54, 57],
    Constants.OPENPOSE_EDGES,
    Constants.LSP_EDGES,
    Constants.OPENPOSE,
    Constants.LSP,
    Constants.LSP_DEVIATION
)

# for i in range(10):

#rando = random.randrange(0, 1000)
# rando = 709
#print(f"chosen image: {rando}")
#ds = deeplake.load("hub://activeloop/lsp-test")
#image = ds.images[rando].numpy()
#groundtruth = ds.keypoints[rando].numpy()

image = cv2.imread('footage/test_image3.jpg')
groundtruth = np.ones([14, 3])

processed = Preprocessing.openpose(image)
preds = otherBenchmark.predict(processed)

keypoints, visibility = Postprocessing.openpose(image, preds, [368, 432])

otherBenchmark.infer_image(image, groundtruth, keypoints)

# otherBenchmark.infer_image(cv2.imread('image.jpg'))
