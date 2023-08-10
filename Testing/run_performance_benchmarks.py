from Old.Frameworks.camera import Constants
import  setup_models as models
from Testing.detectronPose import DetectronPose

VIDEO_PATH = "/home/andreas/PycharmProjects/pythonProject2/Old/Frameworks/footage/video2-remux-edited-vp8.webm"


DATASET_POINTS = Constants.LSP
DATASET_EDGES = Constants.LSP_EDGES
DATASET_DEVIATION = Constants.LSP_DEVIATION

#models.mediapipe.run_video(VIDEO_PATH)

#models.yolo.run_video(VIDEO_PATH)

#models.lwopenpose.run_video(VIDEO_PATH)

models.openpose.infer_video(VIDEO_PATH)

models.movenet.infer_video(VIDEO_PATH)

models.blazepose.infer_video(VIDEO_PATH)

#DetectronPose.run_video(VIDEO_PATH)




