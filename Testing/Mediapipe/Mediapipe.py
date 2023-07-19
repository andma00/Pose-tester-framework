import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
MODEL_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/Mediapipe/pose_landmarker_full.task'
import numpy as np

# Mediapipe default settings used
def run(image):
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,data=image)
    pose_result = None

    with PoseLandmarker.create_from_options(options) as pose_landmarker:
        pose_result = pose_landmarker.detect(mp_image)

    #landmarks = pose_result.pose_landmarks

    landmarks = normalizedLandmarksToArray(pose_result.pose_landmarks[0],image)

    return landmarks

def normalizedLandmarksToArray(landmarks,image):
    width = image.shape[1]
    height = image.shape[0]
    array = []
    for landmark in landmarks:
        array.append([landmark.x * width, landmark.y * height, landmark.visibility])
    return np.array(array)