import random

import cv2
import deeplake

from Frameworks.camera import Postprocessing, Constants, Preprocessing, Openpose
from Frameworks.camera.OtherBenchmark import OtherBenchmark

# TODO Deeplake
# ds = deeplake.load("hub://activeloop/lsp-test")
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
    Constants.MOVENET_EDGES,
    Constants.LSP_EDGES,
    Constants.MOVENET,
    Constants.LSP,
    Constants.LSP_DEVIATION
)

# for i in range(10):

# rando = random.randrange(0, 1000)
rando = 0
#image = ds.images[rando].numpy()
image = cv2.imread('footage/test_image3.jpg')
groundtruth = None
# groundtruth = ds.keypoints[rando].numpy()
processed = Preprocessing.preprocess_openpose(image)
preds = otherBenchmark.predict(processed)
processed = processed.reshape([1, 432, 368, 3])
processed = processed * (2 / 255.0) - 1
heatmaps, pafs = Postprocessing.openpose(processed,preds, [368, 432])
keypoints = Openpose.estimate_pose(heatmaps, pafs)

otherBenchmark.infer_image(image, groundtruth, keypoints)

# otherBenchmark.infer_image(cv2.imread('image.jpg'))
