
from Old.Frameworks.camera import Constants
from Testing import Models
from Testing.LightweightOpenpose.LWOpenpose import LWOpenpose
from Testing.YOLO.YOLO import YOLObench
from Testing.detectronPose.DetectronPose import DetectronPose
from setup_models import Setup
from Testing.Mediapipe.Mediapipe import Mediapipe

setup = Setup('MOCAP')
setup.setup_models()
models = setup.models

openpose = Models.Openpose('OpenPose',
                           '/home/andreas/PycharmProjects/pythonProject2/Testing/models/openpose_ildoonet.tflite',
                           [368, 432], [1, 46, 54, 57], Constants.OPENPOSE_EDGES, Constants.OPENPOSE,
                           setup.DATASET_EDGES,
                           setup.DATASET_POINTS, setup.DATASET_DEVIATION)

movenet = Models.MoveNet('MoveNet',
                         '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
                         [192, 192], [1, 1, 17, 3], Constants.MOVENET_EDGES, Constants.MOVENET,
                         setup.DATASET_EDGES,
                         setup.DATASET_POINTS, setup.DATASET_DEVIATION)
blazepose = Models.BlazePose('BlazePose',
                             '/home/andreas/PycharmProjects/pythonProject2/Testing/models/blazepose_model_lite_float32.tflite',
                             [256, 256], [1, 195], Constants.BLAZEPOSE_EDGES, Constants.BLAZEPOSE,
                             setup.DATASET_EDGES,
                             setup.DATASET_POINTS, setup.DATASET_DEVIATION)

for SUBJECT in setup.SUBJECTS:
    VIDEO_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/video.mp4'

    lwopenpose = LWOpenpose()
    lwopenpose.run_video(VIDEO_PATH)
    lwopenpose.hwmonitor.evaluate(f'{SUBJECT}_Intense')

    movenet.infer_video(VIDEO_PATH)
    movenet.hwmonitor.evaluate(f'{SUBJECT}_Intense')

    openpose.infer_video(VIDEO_PATH)
    openpose.hwmonitor.evaluate(f'{SUBJECT}_Intense')
    #
    blazepose.infer_video(VIDEO_PATH)
    blazepose.hwmonitor.evaluate(f'{SUBJECT}_Intense')

    detectron = DetectronPose()
    detectron.run_video(VIDEO_PATH)
    detectron.hwmonitor.evaluate(f'{SUBJECT}_Intense')

    yolo = YOLObench()
    yolo.run_video(VIDEO_PATH)
    yolo.hwmonitor.evaluate(f'{SUBJECT}_Intense')
    #

    # switch to 'video' for video inference
    mediapipeBench = Mediapipe('video')
    mediapipeBench.run_video(VIDEO_PATH)
    mediapipeBench.hwmonitor.evaluate(f'{SUBJECT}_Intense')






