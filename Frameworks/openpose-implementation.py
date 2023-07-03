from Frameworks.camera.Benchmark import Benchmark

videoplayer = Benchmark(
    modelname='OpenPose',
    modelpath='models/openpose_model.tflite',
    inputdimensions=[640, 640],
    outputShape=[1, 1000],
    transpose_shape=(0, 3, 1, 2)
)

videoplayer.run_performance_benchmark(footage_path='footage/01-Home-LegsNotVisible.mkv')
