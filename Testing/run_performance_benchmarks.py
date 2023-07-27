from Old.Frameworks.camera import Constants
from Old.Frameworks.camera.OtherBenchmark import OtherBenchmark
from Testing.Mediapipe.Mediapipe import Mediapipe
from Testing.YOLO.YOLO import YOLObench
from Testing.LightweightOpenpose.LWOpenpose import LWOpenpose
from mediapipe.tasks.python import vision

VIDEO_PATH = "/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/video2-remux-edited-vp8.webm"

#mediapipe = Mediapipe(vision.RunningMode.VIDEO)
#mediapipe.run_video(VIDEO_PATH)

#yolo = YOLObench()
#yolo.run_video(VIDEO_PATH)

#lwopenpose = LWOpenpose()
#lwopenpose.run_video(VIDEO_PATH)

DATASET_POINTS = Constants.LSP
DATASET_EDGES = Constants.LSP_EDGES
DATASET_DEVIATION = Constants.LSP_DEVIATION

movenet = OtherBenchmark(
    'MoveNet',
    '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lite-model_movenet_singlepose_lightning_3.tflite',
    [192, 192],
    [1, 1, 17, 3],
    Constants.MOVENET_EDGES,
    Constants.MOVENET,
    DATASET_EDGES,
    DATASET_POINTS,
    DATASET_DEVIATION
)

movenet.infer_video(VIDEO_PATH)

