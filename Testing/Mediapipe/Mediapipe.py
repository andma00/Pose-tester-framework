import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/Mediapipe/pose_landmarker_full.task'
import numpy as np


# Mediapipe default settings used
def run(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    PoseLandmarker, options = init_mediapipe(vision.RunningMode.IMAGE)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    pose_result = None

    with PoseLandmarker.create_from_options(options) as pose_landmarker:
        pose_result = pose_landmarker.detect(mp_image)

    # landmarks = pose_result.pose_landmarks
    if len(pose_result.pose_landmarks) == 0:
        print("No landmarks found")
        return np.ones((33, 2))

    landmarks = normalizedLandmarksToArray(pose_result.pose_landmarks[0], image)

    return landmarks[:, :2]


def init_mediapipe(runningmode):
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=runningmode,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5)
    return PoseLandmarker, options


def run_video(video_path):
    PoseLandmarker, options = init_mediapipe(vision.RunningMode.VIDEO)

    cap = cv2.VideoCapture(video_path)
    with PoseLandmarker.create_from_options(options) as pose_landmarker:
        while cap.isOpened():
            success, image = cap.read()
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not success:
                print("Video ended")
                break

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            pose_result = None

            pose_result = pose_landmarker.detect_for_video(mp_image, int(timestamp))

            # landmarks = pose_result.pose_landmarks
            if len(pose_result.pose_landmarks) == 0:
                print("No landmarks found")
                return np.ones((33, 2))

            cv2.putText(image, str(timestamp), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow('Frame', image)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

        cap.release()


def normalizedLandmarksToArray(landmarks, image):
    width = image.shape[1]
    height = image.shape[0]
    array = []
    for landmark in landmarks:
        array.append([landmark.x, landmark.y, landmark.visibility])
    return np.array(array)
