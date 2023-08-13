import random

import deeplake
import Old.Frameworks.camera.Postprocessing as Postprocessing
from Old.Frameworks.camera import Constants, Preprocessing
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

otherBenchmark = OtherBenchmark('BlazePose', 'Frameworks/models/blazepose_model_lite_float32.tflite', [256, 256],
                                [1, 195], Constants.BLAZEPOSE_EDGES, Constants.LSP_EDGES, Constants.BLAZEPOSE,
                                Constants.LSP, Constants.LSP_DEVIATION)

# for i in range(10):

rando = random.randrange(0, 1000)
# rando = 0
image = ds.images[rando].numpy()
groundtruth = ds.keypoints[rando].numpy()

preds = otherBenchmark.predict(Preprocessing.blazepose(image))
keypoints, visibility = Postprocessing.blazepose(image, preds, [256, 256])

otherBenchmark.infer_image(image, groundtruth, keypoints)

# otherBenchmark.infer_image(cv2.imread('image.jpg'))
