from Frameworks.camera.Benchmark import Benchmark

videoplayer = Benchmark(modelname='PoseNet',
                        modelpath='models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite',
                        inputdimensions=[257, 257],
                        outputShape=[1, 9, 17, 9]
                        )

videoplayer.run_performance_benchmark(footage_path='footage/01-Home-LegsNotVisible.mkv')
