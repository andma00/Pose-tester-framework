
import random

import deeplake
from Frameworks.camera.OtherBenchmark import OtherBenchmark

#TODO Deeplake
ds = deeplake.load("hub://activeloop/lsp-test")
print(ds.tensors.keys())

# videoplayer = Benchmark(
#     modelname='BlazePose',
#     modelpath='Frameworks/models/model_float32.tflite',
#     inputdimensions=[256, 256],
#     outputShape=[1, 195]
# )
#videoplayer.run_performance_benchmark(footage_path='Frameworks/footage/01-Home-LegsNotVisible.mkv')


otherBenchmark = OtherBenchmark(modelname='MoveNet',
                        modelpath='models/lite-model_movenet_singlepose_lightning_3.tflite',
                        inputdimensions=[192, 192],
                        outputShape=[1, 1, 17, 3],
                        )

#for i in range(10):

# rando = random.randrange(0, 1000)
rando = 0
image = ds.images[rando].numpy()
keypoints = ds.keypoints[rando].numpy()

otherBenchmark.infer_image(image, keypoints)

#otherBenchmark.infer_image(cv2.imread('image.jpg'))
