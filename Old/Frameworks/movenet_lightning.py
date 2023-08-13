import random

import deeplake

from Old.Frameworks.camera import Postprocessing, Constants, Preprocessing
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark

# TODO Deeplake
ds = deeplake.load("hub://activeloop/lsp-test")
print(ds.tensors.keys())

# videoplayer = Benchmark(
#     modelname='BlazePose',
#     modelpath='Frameworks/models/model_float32.tflite',
#     inputdimensions=[256, 256],
#     outputShape=[1, 195]
# )
# videoplayer.run_performance_benchmark(footage_path='Frameworks/footage/01-Home-LegsNotVisible.mkv')


otherBenchmark = OtherBenchmark('MoveNet', 'models/lite-model_movenet_singlepose_lightning_3.tflite', [192, 192],
                                [1, 1, 17, 3], Constants.MOVENET_EDGES, Constants.LSP_EDGES, Constants.MOVENET,
                                Constants.LSP, Constants.LSP_DEVIATION)

# for i in range(10):

rando = random.randrange(0, 1000)
# rando = 0
image = ds.images[rando].numpy()
groundtruth = ds.keypoints[rando].numpy()

preds = otherBenchmark.predict(Preprocessing.movenet(image))
keypoints, visibility = Postprocessing.movenet(image, preds, [192, 192])

otherBenchmark.infer_image(image, groundtruth, keypoints)

# otherBenchmark.infer_image(cv2.imread('image.jpg'))
