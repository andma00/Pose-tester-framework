import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from Old.Frameworks.camera.Benchmark import HWMonitor
import time

from Testing.Stopwatch import Stopwatch

MODEL_PATH = '/home/andreas/PycharmProjects/pythonProject2/Testing/Mediapipe/pose_landmarker_full.task'
import numpy as np
from matplotlib import pyplot as plt


# Mediapipe default settings used
class Mediapipe:
    def __init__(self, runningmode=vision.RunningMode.IMAGE):
        BaseOptions = mp.tasks.BaseOptions
        self.PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        self.options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=runningmode,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5)
        self.hwmon = HWMonitor('MediaPipe')
        self.stopwatch = Stopwatch('MediaPipe')

    def run(self, image):
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        pose_result = None

        with self.PoseLandmarker.create_from_options(self.options) as pose_landmarker:
            pose_result = pose_landmarker.detect(mp_image)

        # landmarks = pose_result.pose_landmarks
        if len(pose_result.pose_landmarks) == 0:
            print("No landmarks found")
            return np.ones((33, 2))

        landmarks = self.normalizedLandmarksToArray(pose_result.pose_landmarks[0], image)

        return landmarks[:, :2]

    def run_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        with self.PoseLandmarker.create_from_options(self.options) as pose_landmarker:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    print("Video ended")
                    break
                #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                self.stopwatch.start()

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
                pose_result = None

                pose_result = pose_landmarker.detect_for_video(mp_image, int(timestamp))

                # landmarks = pose_result.pose_landmarks
                if len(pose_result.pose_landmarks) == 0:
                    print("No landmarks found")
                    return np.ones((33, 2))

                self.hwmon.run()
                self.stopwatch.stop()

                cv2.putText(image, str(int(self.stopwatch.getcurrentLatency()*1000)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Frame', image)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()
        cv2.destroyAllWindows()
        self.stopwatch.evaluate()
        self.hwmon.evaluate()




    def normalizedLandmarksToArray(self,landmarks, image):
        width = image.shape[1]
        height = image.shape[0]
        array = []
        for landmark in landmarks:
            array.append([landmark.x, landmark.y, landmark.visibility])
        return np.array(array)
