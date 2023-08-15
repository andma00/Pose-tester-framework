from Old.Frameworks.camera import Constants
import  setup_models as models
from Testing.Mediapipe.Mediapipe import Mediapipe

SUBJECTS = [
    'AMa',
    'AWalkaddour',
    'CAkildyiz',
    'CMetin',
    'MZens'
]
for SUBJECT in SUBJECTS:
    VIDEO_PATH = f'/home/andreas/PycharmProjects/pythonProject2/Testing/MotionCapture/Data/Intense/{SUBJECT}/video.mp4'


    # DATASET_POINTS = Constants.LSP
    # DATASET_EDGES = Constants.LSP_EDGES
    # DATASET_DEVIATION = Constants.LSP_DEVIATION

    models.detectronPose.run_video(VIDEO_PATH)
    models.detectronPose.hwmonitor.evaluate(f'{SUBJECT}_Intense')

    #models.yoloBench.run_video(VIDEO_PATH)
    #models.yoloBench.hwmonitor.evaluate(f'{SUBJECT}_Intense')
    #

    #models.lwopenpose.run_video(VIDEO_PATH)
    #models.lwopenpose.hwmonitor.evaluate(f'{SUBJECT}_Intense')

    #models.openpose.infer_video(VIDEO_PATH)
    #models.openpose.hwmonitor.evaluate(f'{SUBJECT}_Intense')
    #
    # mediapipeObject = Mediapipe('video')
    # mediapipeObject.run_video(VIDEO_PATH)
    # mediapipeObject.hwmonitor.evaluate(f'{SUBJECT}_Intense')
    #
    #models.movenet.infer_video(VIDEO_PATH)
    #models.movenet.hwmonitor.evaluate(f'{SUBJECT}_Intense')
    #
    #models.blazepose.infer_video(VIDEO_PATH)
    #models.blazepose.hwmonitor.evaluate(f'{SUBJECT}_Intense')





