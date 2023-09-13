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
    def __init__(self, runningmode):
        BaseOptions = mp.tasks.BaseOptions
        self.PoseLandmarker = mp.tasks.vision.PoseLandmarker
        if runningmode == 'video':
            self.runningmode = vision.RunningMode.VIDEO
        elif runningmode == 'image':
            self.runningmode = vision.RunningMode.IMAGE
        else:
            self.runningmode = vision.RunningMode.IMAGE

        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        self.options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=self.runningmode,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5)
        self.hwmonitor = HWMonitor('MediaPipe')
        self.pose_landmarker = self.PoseLandmarker.create_from_options(self.options)

    def run(self, image):
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        pose_result = None

        pose_result = self.pose_landmarker.detect(mp_image)

        # landmarks = pose_result.pose_landmarks
        if len(pose_result.pose_landmarks) == 0:
            #print("No landmarks found")
            return np.zeros((33, 2))

        landmarks = self.normalizedLandmarksToArray(pose_result.pose_landmarks[0], image)

        return landmarks[:, :2]

    def run_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        currentframe = 0
        while cap.isOpened():
            success, image = cap.read()
            startTime = time.time()
            if not success:
                print("Video ended")
                break
            #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            pose_result = None

            pose_result = self.pose_landmarker.detect_for_video(mp_image, int(timestamp))

            # landmarks = pose_result.pose_landmarks
            if len(pose_result.pose_landmarks) == 0:
                print("No landmarks found")
                return np.ones((33, 2))

            endTime = time.time()
            self.hwmonitor.frameTimes.append(endTime - startTime)
            if (self.hwmonitor.getAverageFrameTime() > self.hwmonitor.timeout) :
                 print("Mediapipe : Frame time too high, exiting")
                 break

            self.hwmonitor.run()
            currentframe += 1
            print(f'Frame {currentframe} : {endTime - startTime}')

            #cv2.imshow('Frame', image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def run_video_frame(self,frame):
        #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        timestamp = time.time()

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        pose_result = None

        pose_result = self.pose_landmarker.detect_for_video(mp_image, int(timestamp))

        # landmarks = pose_result.pose_landmarks
        if len(pose_result.pose_landmarks) == 0:
            print("No landmarks found")
            return np.zeros((33, 2))

        return self.normalizedLandmarksToArray(pose_result.pose_landmarks[0], frame)[:, :2]



    def normalizedLandmarksToArray(self,landmarks, image):
        width = image.shape[1]
        height = image.shape[0]
        array = []
        for landmark in landmarks:
            array.append([landmark.x, landmark.y, landmark.visibility])
        return np.array(array)
